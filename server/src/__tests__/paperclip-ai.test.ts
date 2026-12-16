import { generateKeyPairSync, verify } from "node:crypto";
import { createServer, type Server } from "node:http";
import express from "express";
import { describe, expect, it } from "vitest";
import {
  AI_BILLING_POLICY_SUBSCRIPTION_ONLY_ERROR_CODE,
  aiProviderRoutingSchema,
  aiProviderSetupPreset,
  createAiConnectionSchema,
  isAiConnectionCompatible,
} from "@paperclipai/shared";
import { forbidden, unprocessable } from "../errors.js";
import { managedProviderRouting } from "../services/ai-provider-routing.js";
import { resolvePaperclipMigrationModel } from "../services/cloud-trial-migration.js";
import { invalidateInstanceSettingsCache } from "../services/instance-settings-cache.js";
import { createPaperclipAiController } from "../services/paperclip-ai.js";
import { paperclipAiInternalProxyRoutes } from "../routes/paperclip-ai.js";

function makeManagedConfig(enablePaperclipAi: boolean): string {
  return JSON.stringify({
    v: 1,
    mode: "cloud",
    catalogVersion: "test",
    plugins: { autoInstall: [] },
    environments: [],
    features: { enablePaperclipAi },
  });
}

function makeFakeDb(enabled: boolean) {
  const rows = [
    {
      id: "instance-1",
      singletonKey: "default",
      experimental: { enablePaperclipAi: enabled },
      general: {},
      createdAt: new Date(),
      updatedAt: new Date(),
    },
  ];
  const query = Object.assign(Promise.resolve(rows), {
    limit: async () => rows,
  });
  return {
    select: () => ({
      from: () => ({
        where: () => query,
      }),
    }),
  } as unknown as Parameters<ReturnType<typeof createPaperclipAiController>["getConfig"]>[0];
}

function makeEd25519Keypair() {
  const kp = generateKeyPairSync("ed25519");
  const privJwk = kp.privateKey.export({ format: "jwk" }) as { d: string };
  const pubKey = kp.publicKey;
  return {
    privateKeyBase64Url: privJwk.d,
    verifySignature: (method: string, pathname: string, stackId: string, timestamp: string, sig: string) =>
      verify(
        null,
        Buffer.from(`${method}\n${pathname}\n${stackId}\n${timestamp}`, "utf8"),
        pubKey,
        Buffer.from(sig, "base64url"),
      ),
  };
}

async function startExpressServer(app: express.Express): Promise<{ server: Server; baseUrl: string; close: () => Promise<void> }> {
  const server = createServer(app);
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (!addr || typeof addr === "string") throw new Error("Expected numeric port");
  return {
    server,
    baseUrl: `http://127.0.0.1:${addr.port}`,
    close: async () => {
      server.closeAllConnections();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}

describe("Paperclip AI shared schemas and routing", () => {
  it("validates managed paperclip connections without user API keys and rejects overrides", () => {
    const valid = createAiConnectionSchema.safeParse({
      provider: "paperclip",
      method: "api_key",
      name: "Paperclip AI",
      ownership: "shared",
      routing: {
        kind: "paperclip",
        protocol: "chat",
        auth: "bearer",
        models: [],
      },
      allAgents: true,
    });
    expect(valid.success).toBe(true);

    const withApiKey = createAiConnectionSchema.safeParse({
      provider: "paperclip",
      method: "api_key",
      name: "Paperclip AI",
      ownership: "shared",
      apiKey: "should-not-be-supplied",
      routing: { kind: "paperclip", protocol: "chat", auth: "bearer", models: [] },
    });
    expect(withApiKey.success).toBe(false);

    const withBaseUrl = aiProviderRoutingSchema.safeParse({
      kind: "paperclip",
      protocol: "chat",
      auth: "bearer",
      baseUrl: "https://evil.example/v1",
      models: [],
    });
    expect(withBaseUrl.success).toBe(false);

    expect(
      isAiConnectionCompatible(
        {
          provider: "paperclip",
          method: "api_key",
          routing: { kind: "paperclip", protocol: "chat", auth: "bearer", models: [] },
        },
        "paperclip_runner",
        "paperclip/default",
        "opencode",
      ),
    ).toBe(true);
    expect(
      isAiConnectionCompatible(
        {
          provider: "paperclip",
          method: "api_key",
          routing: { kind: "paperclip", protocol: "chat", auth: "bearer", models: [] },
        },
        "claude_local",
        "paperclip/default",
      ),
    ).toBe(false);

    expect(aiProviderSetupPreset("paperclip")).toEqual({
      provider: "paperclip",
      protocol: "chat",
      label: "Paperclip",
    });

    // Migration resolves Paperclip model from live catalog instead of hardcoding `paperclip/default`
    const balancedCatalog = {
      enabled: true,
      gatewayBaseUrl: "https://cloud.example.com/v1/tenant/paperclip-ai/v1",
      defaultModel: "balanced",
      models: [
        { id: "balanced", label: "Balanced", protocols: ["chat" as const] },
        { id: "fast", label: "Fast", protocols: ["chat" as const] },
      ],
    };
    expect(resolvePaperclipMigrationModel(balancedCatalog)).toBe("paperclip/balanced");
    expect(resolvePaperclipMigrationModel(balancedCatalog, "fast")).toBe("paperclip/fast");
    expect(resolvePaperclipMigrationModel(balancedCatalog, undefined, "paperclip/nonexistent")).toBe("paperclip/balanced");
    expect(() => resolvePaperclipMigrationModel(balancedCatalog, "nonexistent")).toThrow(/not available/i);
    expect(() => resolvePaperclipMigrationModel({ enabled: false, models: [] })).toThrow(/not enabled/i);

    const projected = managedProviderRouting(
      {
        kind: "paperclip",
        protocol: "chat",
        auth: "bearer",
        baseUrl: "http://127.0.0.1:3100/api/internal/paperclip-ai/v1",
        models: [],
      },
      "opencode_local",
      "pcai_v1.fixture",
      "paperclip/default",
    );
    expect(projected.env.PAPERCLIP_AI_PROVIDER_URL).toBe("http://127.0.0.1:3100/api/internal/paperclip-ai/v1");
    expect(projected.env.PAPERCLIP_AI_PROVIDER_KEY).toBe("pcai_v1.fixture");
    expect(projected.config.model).toBe("paperclip/default");
  });
});

describe("Paperclip AI controller and two-hop proxy", () => {
  it("fails closed with zero network calls when enablePaperclipAi is false", async () => {
    let fetchCalls = 0;
    const kp = makeEd25519Keypair();
    const controller = createPaperclipAiController({
      env: {
        PAPERCLIP_CLOUD_STACK_ID: "stack-test-1",
        PAPERCLIP_CLOUD_API_ORIGIN: "https://cloud.example.com",
        PAPERCLIP_CLOUD_CONNECTOR_SIGN_PRIVATE_KEY: kp.privateKeyBase64Url,
        PAPERCLIP_MANAGED_CONFIG: makeManagedConfig(false),
      },
      fetchImpl: async () => {
        fetchCalls += 1;
        return new Response("{}", { status: 200 });
      },
    });

    const db = makeFakeDb(false);
    const config = await controller.getConfig(db);
    expect(config).toEqual({ enabled: false, reason: "feature_disabled", models: [] });
    expect(fetchCalls).toBe(0);

    await expect(
      controller.prepareRuntime(db, {
        companyId: "cmp-1",
        agentId: "agt-1",
        connectionId: "conn-1",
        grantId: "grant-1",
        responsibleUserId: "user-1",
        bindingMode: "shared",
      }),
    ).rejects.toThrow(/not enabled/i);
  });

  it("fetches Cloud config with Ed25519 signing, mints scoped proxy tokens, and streams completions", async () => {
    const kp = makeEd25519Keypair();
    const stackId = "stack-paperclip-staging";
    const cloudCalls: Array<{
      method: string;
      pathname: string;
      verified: boolean;
      companyId?: string;
      agentId?: string;
      body?: Record<string, unknown>;
    }> = [];

    const cloudServer = createServer(async (req, res) => {
      const url = new URL(req.url ?? "/", "http://127.0.0.1");
      const sig = String(req.headers["x-paperclip-cloud-stack-signature"] ?? "");
      const ts = String(req.headers["x-paperclip-cloud-stack-timestamp"] ?? "");
      const reqStackId = String(req.headers["x-paperclip-cloud-stack-id"] ?? "");
      const verified =
        reqStackId === stackId &&
        kp.verifySignature(req.method ?? "GET", url.pathname, reqStackId, ts, sig);

      if (req.method === "GET" && url.pathname === "/v1/tenant/paperclip-ai/config") {
        cloudCalls.push({ method: "GET", pathname: url.pathname, verified });
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            enabled: true,
            gatewayBaseUrl: `http://127.0.0.1:${(cloudServer.address() as { port: number }).port}/v1/tenant/paperclip-ai/v1`,
            defaultModel: "default",
            models: [{ id: "default", label: "Paperclip AI", protocols: ["chat"] }],
          }),
        );
        return;
      }

      if (req.method === "POST" && url.pathname === "/v1/tenant/paperclip-ai/v1/chat/completions") {
        const chunks: Buffer[] = [];
        for await (const chunk of req) chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
        const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>;
        cloudCalls.push({
          method: "POST",
          pathname: url.pathname,
          verified,
          companyId: typeof req.headers["x-paperclip-company-id"] === "string" ? req.headers["x-paperclip-company-id"] : undefined,
          agentId: typeof req.headers["x-paperclip-agent-id"] === "string" ? req.headers["x-paperclip-agent-id"] : undefined,
          body,
        });
        res.writeHead(200, { "content-type": "text/event-stream; charset=utf-8", "x-request-id": "cloud-req-1" });
        res.write(`data: ${JSON.stringify({ id: "cmpl-1", choices: [{ delta: { content: "hello from cloud" } }] })}\n\n`);
        res.end("data: [DONE]\n\n");
        return;
      }

      res.writeHead(404).end();
    });

    await new Promise<void>((resolve) => cloudServer.listen(0, "127.0.0.1", resolve));
    const cloudPort = (cloudServer.address() as { port: number }).port;
    const cloudOrigin = `http://127.0.0.1:${cloudPort}`;

    const controller = createPaperclipAiController({
      env: {
        PAPERCLIP_API_URL: "http://127.0.0.1:3100",
        PAPERCLIP_CLOUD_STACK_ID: stackId,
        PAPERCLIP_CLOUD_API_ORIGIN: cloudOrigin,
        PAPERCLIP_CLOUD_CONNECTOR_SIGN_PRIVATE_KEY: kp.privateKeyBase64Url,
        PAPERCLIP_MANAGED_CONFIG: makeManagedConfig(true),
      },
    });

    const app = express();
    app.use("/api/internal/paperclip-ai", paperclipAiInternalProxyRoutes(controller));
    const proxyServer = await startExpressServer(app);

    try {
      const db = makeFakeDb(true);
      const availability = await controller.getAvailability(db);
      expect(availability).toEqual({
        enabled: true,
        defaultModel: "default",
        models: [{ id: "default", label: "Paperclip AI", protocols: ["chat"] }],
      });
      // Redacted: gatewayBaseUrl is never exposed in browser availability
      expect("gatewayBaseUrl" in availability).toBe(false);

      const prepared = await controller.prepareRuntime(db, {
        companyId: "cmp-pap",
        agentId: "agt-1",
        connectionId: "conn-1",
        grantId: "grant-1",
        responsibleUserId: "user-1",
        bindingMode: "shared",
        model: "paperclip/default",
      });
      expect(prepared.routedModel).toBe("paperclip/default");
      expect(prepared.token.startsWith("pcai_v1.")).toBe(true);
      const preparedAgain = await controller.prepareRuntime(db, {
        companyId: "cmp-pap",
        agentId: "agt-1",
        connectionId: "conn-1",
        grantId: "grant-1",
        responsibleUserId: "user-1",
        bindingMode: "shared",
        model: "paperclip/default",
      });
      expect(preparedAgain.token).not.toBe(prepared.token);

      // Unauthenticated proxy call is rejected 401
      const unauth = await fetch(`${proxyServer.baseUrl}/api/internal/paperclip-ai/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ model: "default", messages: [] }),
      });
      expect(unauth.status).toBe(401);

      // Mismatched model rejected 403
      const wrongModel = await fetch(`${proxyServer.baseUrl}/api/internal/paperclip-ai/v1/chat/completions`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: `Bearer ${prepared.token}`,
        },
        body: JSON.stringify({ model: "gpt-4o", messages: [] }),
      });
      expect(wrongModel.status).toBe(403);

      // Valid streaming completion forwards through signed Ed25519 Cloud hop
      const ok = await fetch(`${proxyServer.baseUrl}/api/internal/paperclip-ai/v1/chat/completions`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: `Bearer ${prepared.token}`,
        },
        body: JSON.stringify({ model: "default", stream: true, messages: [{ role: "user", content: "hi" }] }),
      });
      expect(ok.status).toBe(200);
      expect(ok.headers.get("x-request-id")).toBe("cloud-req-1");
      const text = await ok.text();
      expect(text).toContain("hello from cloud");

      expect(cloudCalls).toHaveLength(2);
      expect(cloudCalls[0]?.verified).toBe(true);
      expect(cloudCalls[1]?.verified).toBe(true);
      expect(cloudCalls[1]?.companyId).toBe("cmp-pap");
      expect(cloudCalls[1]?.agentId).toBe("agt-1");
    } finally {
      await proxyServer.close();
      cloudServer.closeAllConnections();
      await new Promise<void>((resolve) => cloudServer.close(() => resolve()));
    }
  });

  it("rejects expired proxy tokens and enforces live access revalidation on every request", async () => {
    const kp = makeEd25519Keypair();
    const stackId = "stack-paperclip-reval";
    let clockMs = 1_750_000_000_000;
    let accessMode: "allow" | "uninstalled" | "billing_blocked" = "allow";
    let featureEnabled = true;
    let cloudCompletionCalls = 0;

    const cloudServer = createServer((req, res) => {
      const url = new URL(req.url ?? "/", "http://127.0.0.1");
      if (req.method === "GET" && url.pathname === "/v1/tenant/paperclip-ai/config") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            enabled: true,
            gatewayBaseUrl: `http://127.0.0.1:${(cloudServer.address() as { port: number }).port}/v1/tenant/paperclip-ai/v1`,
            defaultModel: "balanced",
            models: [{ id: "balanced", label: "Paperclip Balanced", protocols: ["chat"] }],
          }),
        );
        return;
      }
      if (req.method === "POST" && url.pathname === "/v1/tenant/paperclip-ai/v1/chat/completions") {
        cloudCompletionCalls += 1;
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ id: "cmpl-ok", model: "balanced", choices: [] }));
        return;
      }
      res.writeHead(404).end();
    });

    await new Promise<void>((resolve) => cloudServer.listen(0, "127.0.0.1", resolve));
    const cloudPort = (cloudServer.address() as { port: number }).port;

    const envObj: Record<string, string | undefined> = {
      PAPERCLIP_API_URL: "http://127.0.0.1:3100",
      PAPERCLIP_CLOUD_STACK_ID: stackId,
      PAPERCLIP_CLOUD_API_ORIGIN: `http://127.0.0.1:${cloudPort}`,
      PAPERCLIP_CLOUD_CONNECTOR_SIGN_PRIVATE_KEY: kp.privateKeyBase64Url,
      PAPERCLIP_MANAGED_CONFIG: makeManagedConfig(true),
    };

    const controller = createPaperclipAiController({
      env: envObj,
      now: () => clockMs,
      proxyTokenTtlSeconds: 60,
      revalidateAccess: async (_db, token, probeAllowance) => {
        expect(token.responsibleUserId).toBe("user-alice");
        expect(token.bindingMode).toBe("shared");
        if (accessMode === "uninstalled") {
          if (probeAllowance?.allowUninstalledShared) return;
          throw forbidden("This connection is not permitted for this agent");
        }
        if (accessMode === "billing_blocked") {
          throw unprocessable("Subscription-only policy", {
            code: AI_BILLING_POLICY_SUBSCRIPTION_ONLY_ERROR_CODE,
          });
        }
      },
    });

    const dynamicDb = {
      select: () => ({
        from: () => ({
          where: () => {
            const rows = [
              {
                id: "instance-1",
                singletonKey: "default",
                experimental: { enablePaperclipAi: featureEnabled },
                general: {},
                createdAt: new Date(),
                updatedAt: new Date(),
              },
            ];
            return Object.assign(Promise.resolve(rows), {
              limit: async () => rows,
            });
          },
        }),
      }),
    } as unknown as Parameters<ReturnType<typeof createPaperclipAiController>["getConfig"]>[0];

    const app = express();
    app.use("/api/internal/paperclip-ai", paperclipAiInternalProxyRoutes(controller, dynamicDb));
    const proxyServer = await startExpressServer(app);

    try {
      const prepared = await controller.prepareRuntime(dynamicDb, {
        companyId: "cmp-1",
        agentId: "agt-1",
        connectionId: "conn-1",
        grantId: "grant-1",
        responsibleUserId: "user-alice",
        bindingMode: "shared",
      });
      expect(prepared.routedModel).toBe("paperclip/balanced");

      // 1. Valid unexpired token with active access succeeds
      const ok = await fetch(`${proxyServer.baseUrl}/api/internal/paperclip-ai/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json", authorization: `Bearer ${prepared.token}` },
        body: JSON.stringify({ model: "balanced", messages: [] }),
      });
      expect(ok.status).toBe(200);
      expect(cloudCompletionCalls).toBe(1);

      // 2. Uninstalled agent immediately blocked for normal run tokens even while unexpired
      accessMode = "uninstalled";
      const uninstalled = await fetch(`${proxyServer.baseUrl}/api/internal/paperclip-ai/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json", authorization: `Bearer ${prepared.token}` },
        body: JSON.stringify({ model: "balanced", messages: [] }),
      });
      expect(uninstalled.status).toBe(403);
      expect(cloudCompletionCalls).toBe(1);

      // 2b. Draft connection probe with allowUninstalledShared works until released
      const draftProbe = await controller.prepareRuntime(dynamicDb, {
        companyId: "cmp-1",
        agentId: "agt-1",
        connectionId: "conn-1",
        grantId: "grant-1",
        responsibleUserId: "user-alice",
        bindingMode: "shared",
        allowUninstalledShared: true,
      });
      const probeOk = await fetch(`${proxyServer.baseUrl}/api/internal/paperclip-ai/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json", authorization: `Bearer ${draftProbe.token}` },
        body: JSON.stringify({ model: "balanced", messages: [] }),
      });
      expect(probeOk.status).toBe(200);
      expect(cloudCompletionCalls).toBe(2);

      // Releasing the probe immediately revokes the uninstalled allowance
      draftProbe.release();
      const probeAfterRelease = await fetch(`${proxyServer.baseUrl}/api/internal/paperclip-ai/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json", authorization: `Bearer ${draftProbe.token}` },
        body: JSON.stringify({ model: "balanced", messages: [] }),
      });
      expect(probeAfterRelease.status).toBe(403);
      expect(cloudCompletionCalls).toBe(2);

      // 3. Subscription-only billing policy blocks with 403
      accessMode = "billing_blocked";
      const billingBlocked = await fetch(`${proxyServer.baseUrl}/api/internal/paperclip-ai/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json", authorization: `Bearer ${prepared.token}` },
        body: JSON.stringify({ model: "balanced", messages: [] }),
      });
      expect(billingBlocked.status).toBe(403);
      const billingJson = (await billingBlocked.json()) as { error: { code: string } };
      expect(billingJson.error.code).toBe(AI_BILLING_POLICY_SUBSCRIPTION_ONLY_ERROR_CODE);
      expect(cloudCompletionCalls).toBe(2);

      // 4. Feature flag disabled fails closed with 403
      accessMode = "allow";
      featureEnabled = false;
      envObj.PAPERCLIP_MANAGED_CONFIG = makeManagedConfig(false);
      invalidateInstanceSettingsCache();
      const disabledRes = await fetch(`${proxyServer.baseUrl}/api/internal/paperclip-ai/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json", authorization: `Bearer ${prepared.token}` },
        body: JSON.stringify({ model: "balanced", messages: [] }),
      });
      expect(disabledRes.status).toBe(403);
      expect(cloudCompletionCalls).toBe(2);

      // 5. Advancing clock past 60s TTL rejects token with 401
      featureEnabled = true;
      envObj.PAPERCLIP_MANAGED_CONFIG = makeManagedConfig(true);
      invalidateInstanceSettingsCache();
      clockMs += 61_000;
      const expired = await fetch(`${proxyServer.baseUrl}/api/internal/paperclip-ai/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json", authorization: `Bearer ${prepared.token}` },
        body: JSON.stringify({ model: "balanced", messages: [] }),
      });
      expect(expired.status).toBe(401);
      expect(cloudCompletionCalls).toBe(2);
    } finally {
      await proxyServer.close();
      cloudServer.closeAllConnections();
      await new Promise<void>((resolve) => cloudServer.close(() => resolve()));
    }
  });
});
