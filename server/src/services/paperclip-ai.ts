import { createHash, createHmac, randomBytes, timingSafeEqual } from "node:crypto";
import type { IncomingMessage, ServerResponse } from "node:http";
import { Readable } from "node:stream";
import type { ReadableStream as NodeReadableStream } from "node:stream/web";
import { and, eq, ne } from "drizzle-orm";
import { agents, type Db } from "@paperclipai/db";
import {
  AI_BILLING_POLICY_SUBSCRIPTION_ONLY_ERROR_CODE,
  aiConnectionMetadataSchema,
  type AiConnectionBinding,
  type PaperclipAiAvailability,
  type PaperclipAiCatalogModel,
} from "@paperclipai/shared";
import { HttpError, unprocessable } from "../errors.js";
import { pipelineToResponse } from "../http/response-pipeline.js";
import { logger } from "../middleware/logger.js";
import { aiConnectionService } from "./ai-connections.js";
import { getCloudStackContext, type CloudInstanceEnv } from "./cloud-instance.js";
import { onCloudRuntimeIdentityChange } from "./cloud-runtime-identity.js";
import { buildCloudStackEd25519Headers, readJsonRecord } from "./cloud-stack-auth.js";
import { instanceSettingsService } from "./instance-settings.js";

const CONFIG_TTL_MS = 60_000;
const PROXY_REQUEST_TIMEOUT_MS = 180_000;
const MAX_PROXY_REQUEST_BYTES = 16 * 1024 * 1024;
const SIGNED_TOKEN_PREFIX = "pcai_v1.";
const DEFAULT_PROXY_TOKEN_TTL_SECONDS = 3_600;
const MAX_PROXY_TOKEN_TTL_SECONDS = 7_200;
// 10 minutes covers cold-sandbox installer setup (up to 240s) + environment probe;
// the allowance is revoked immediately via `release()` as soon as cleanup runs.
const PROBE_PROXY_TOKEN_TTL_SECONDS = 600;
const PROXY_TOKEN_CLOCK_SKEW_SECONDS = 60;
const DISALLOWED_GATEWAY_OVERRIDE_FIELDS = ["models", "route", "plugins", "transforms"] as const;

export interface PaperclipAiConfig {
  enabled: boolean;
  reason?: string;
  gatewayBaseUrl?: string;
  defaultModel?: string;
  models: readonly PaperclipAiCatalogModel[];
}

interface CachedConfig {
  config: PaperclipAiConfig;
  fetchedAtMs: number;
}

export interface SignedPaperclipAiProxyToken {
  companyId: string;
  agentId: string;
  connectionId: string;
  grantId: string;
  allowedModel: string;
  responsibleUserId: string | null;
  bindingMode: AiConnectionBinding["mode"];
  issuedAtSec: number;
  expiresAtSec: number;
  jti: string;
}

export interface PreparedPaperclipAiRuntime {
  proxyUrl: string;
  token: string;
  logicalModel: string;
  routedModel: string;
  secretValues: string[];
  /** Revokes any short-lived probe allowance tied to this prepared runtime. */
  release: () => void;
}

export interface PaperclipAiControllerOptions {
  env?: CloudInstanceEnv;
  fetchImpl?: typeof fetch;
  now?: () => number;
  /** Short-lived proxy token lifetime in seconds (default 3600, capped at 7200). */
  proxyTokenTtlSeconds?: number;
  /** Optional hook for tests to supply custom DB access revalidation. */
  revalidateAccess?: (
    db: Db,
    token: SignedPaperclipAiProxyToken,
    probeAllowance?: { allowUninstalledPersonal: boolean; allowUninstalledShared: boolean },
  ) => Promise<void>;
}

function stripPaperclipModelPrefix(raw: string): string {
  const trimmed = raw.trim();
  return trimmed.startsWith("paperclip/") ? trimmed.slice("paperclip/".length).trim() : trimmed;
}

function validateGatewayBaseUrl(raw: unknown): string | undefined {
  if (typeof raw !== "string") return undefined;
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  try {
    const parsed = new URL(trimmed);
    const hostname = parsed.hostname.toLowerCase();
    const isLoopback = hostname === "127.0.0.1" || hostname === "localhost" || hostname === "[::1]" || hostname === "::1";
    if (parsed.username || parsed.password || parsed.search || parsed.hash) return undefined;
    if (parsed.protocol !== "https:" && !(parsed.protocol === "http:" && isLoopback)) return undefined;
    return trimmed.replace(/\/+$/, "");
  } catch {
    return undefined;
  }
}

function parseCatalogModels(raw: unknown): PaperclipAiCatalogModel[] {
  if (!Array.isArray(raw)) return [];
  const models: PaperclipAiCatalogModel[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object" || Array.isArray(item)) continue;
    const rec = item as Record<string, unknown>;
    const id = typeof rec.id === "string" ? rec.id.trim() : "";
    const label = typeof rec.label === "string" ? rec.label.trim() : id;
    if (!id) continue;
    const protocols = Array.isArray(rec.protocols)
      ? rec.protocols.filter((p): p is "chat" => p === "chat")
      : ["chat" as const];
    models.push({
      id,
      label: label || id,
      protocols: protocols.length > 0 ? protocols : ["chat"],
    });
  }
  return models;
}

function deriveProxyTokenSigningKey(env: CloudInstanceEnv): Buffer {
  const seed =
    env.PAPERCLIP_CLOUD_CONNECTOR_SIGN_PRIVATE_KEY?.trim() ||
    env.PAPERCLIP_CLOUD_TENANT_SERVER_TOKEN?.trim() ||
    env.PAPERCLIP_AGENT_JWT_SECRET?.trim() ||
    env.BETTER_AUTH_SECRET?.trim();
  if (seed) {
    return createHash("sha256")
      .update("paperclip-ai-proxy-token-v1:")
      .update(seed)
      .digest();
  }
  return randomBytes(32);
}

function writeProxyJsonError(res: ServerResponse, status: number, code: string, message: string): void {
  if (res.headersSent || res.writableEnded) return;
  res.statusCode = status;
  res.setHeader("content-type", "application/json");
  res.setHeader("cache-control", "no-store");
  res.end(
    JSON.stringify({
      error: {
        code,
        message,
      },
    }),
  );
}

/**
 * Core controller for the managed Paperclip AI connection (independent of the
 * legacy `free_inference_1` onboarding trial).
 *
 * Security boundary:
 * - Core fetches only the redacted logical model catalog from Cloud using the
 *   stack's Ed25519 key.
 * - Sandboxes/runners receive only an HMAC-signed local proxy token bound to
 *   `(companyId, agentId, connectionId, grantId, allowedModel)` pointing at
 *   Core's `/api/internal/paperclip-ai/v1`.
 * - Core signs the outbound hop to Cloud's gateway with the stack Ed25519 key;
 *   stack signing keys never enter sandboxes, and upstream provider keys never
 *   leave Paperclip Cloud.
 */
export function createPaperclipAiController(opts: PaperclipAiControllerOptions = {}) {
  const env = opts.env ?? process.env;
  const fetchImpl = opts.fetchImpl ?? fetch;
  const now = opts.now ?? Date.now;
  const signingKey = deriveProxyTokenSigningKey(env);
  const rawTtl = opts.proxyTokenTtlSeconds ?? DEFAULT_PROXY_TOKEN_TTL_SECONDS;
  const proxyTokenTtlSeconds =
    Number.isFinite(rawTtl) && rawTtl >= 1
      ? Math.min(Math.floor(rawTtl), MAX_PROXY_TOKEN_TTL_SECONDS)
      : DEFAULT_PROXY_TOKEN_TTL_SECONDS;

  let cached: CachedConfig | null = null;
  let inflightFetch: Promise<PaperclipAiConfig> | null = null;
  const activeProbeAllowances = new Map<
    string,
    { allowUninstalledPersonal: boolean; allowUninstalledShared: boolean; expiresAtMs: number }
  >();

  function pruneExpiredProbeAllowances(): void {
    const currentMs = now();
    for (const [jti, entry] of activeProbeAllowances) {
      if (entry.expiresAtMs <= currentMs) {
        activeProbeAllowances.delete(jti);
      }
    }
  }

  if (env === process.env) {
    onCloudRuntimeIdentityChange(() => {
      cached = null;
    });
  }

  function signProxyToken(input: {
    companyId: string;
    agentId: string;
    connectionId: string;
    grantId: string;
    allowedModel: string;
    responsibleUserId: string | null;
    bindingMode: AiConnectionBinding["mode"];
    ttlSeconds?: number;
  }): { token: string; jti: string; expiresAtMs: number } {
    const ttl = Math.min(input.ttlSeconds ?? proxyTokenTtlSeconds, MAX_PROXY_TOKEN_TTL_SECONDS);
    const issuedAtSec = Math.floor(now() / 1000);
    const expiresAtSec = issuedAtSec + ttl;
    const jti = randomBytes(12).toString("base64url");
    const payloadB64 = Buffer.from(
      JSON.stringify({
        c: input.companyId,
        a: input.agentId,
        conn: input.connectionId,
        g: input.grantId,
        m: input.allowedModel,
        u: input.responsibleUserId,
        bm: input.bindingMode,
        iat: issuedAtSec,
        exp: expiresAtSec,
        jti,
      }),
      "utf8",
    ).toString("base64url");
    const sigB64 = createHmac("sha256", signingKey).update(payloadB64).digest("base64url");
    return {
      token: `${SIGNED_TOKEN_PREFIX}${payloadB64}.${sigB64}`,
      jti,
      expiresAtMs: expiresAtSec * 1000,
    };
  }

  function verifyProxyToken(presented: string): SignedPaperclipAiProxyToken | null {
    if (!presented.startsWith(SIGNED_TOKEN_PREFIX)) return null;
    const rest = presented.slice(SIGNED_TOKEN_PREFIX.length);
    const dotIndex = rest.indexOf(".");
    if (dotIndex <= 0 || dotIndex === rest.length - 1 || rest.indexOf(".", dotIndex + 1) !== -1) {
      return null;
    }
    const payloadB64 = rest.slice(0, dotIndex);
    const sigB64 = rest.slice(dotIndex + 1);
    const expectedSigB64 = createHmac("sha256", signingKey).update(payloadB64).digest("base64url");
    const actualBuf = Buffer.from(sigB64, "utf8");
    const expectedBuf = Buffer.from(expectedSigB64, "utf8");
    if (actualBuf.length !== expectedBuf.length || !timingSafeEqual(actualBuf, expectedBuf)) {
      return null;
    }
    try {
      const parsed = readJsonRecord(JSON.parse(Buffer.from(payloadB64, "base64url").toString("utf8")));
      const companyId = typeof parsed.c === "string" ? parsed.c.trim() : "";
      const agentId = typeof parsed.a === "string" ? parsed.a.trim() : "";
      const connectionId = typeof parsed.conn === "string" ? parsed.conn.trim() : "";
      const grantId = typeof parsed.g === "string" ? parsed.g.trim() : "";
      const allowedModel = typeof parsed.m === "string" ? parsed.m.trim() : "";
      const responsibleUserId =
        parsed.u === null
          ? null
          : typeof parsed.u === "string" && parsed.u.trim()
            ? parsed.u.trim()
            : undefined;
      const bindingMode =
        parsed.bm === "shared" || parsed.bm === "delegated" || parsed.bm === "responsible_user"
          ? parsed.bm
          : undefined;
      const issuedAtSec = typeof parsed.iat === "number" && Number.isInteger(parsed.iat) ? parsed.iat : -1;
      const expiresAtSec = typeof parsed.exp === "number" && Number.isInteger(parsed.exp) ? parsed.exp : -1;
      const jti = typeof parsed.jti === "string" ? parsed.jti.trim() : "";
      if (
        !companyId ||
        !agentId ||
        !connectionId ||
        !grantId ||
        !allowedModel ||
        responsibleUserId === undefined ||
        !bindingMode ||
        !jti ||
        issuedAtSec <= 0 ||
        expiresAtSec <= issuedAtSec ||
        expiresAtSec - issuedAtSec > MAX_PROXY_TOKEN_TTL_SECONDS
      ) {
        return null;
      }
      const nowSec = Math.floor(now() / 1000);
      if (issuedAtSec > nowSec + PROXY_TOKEN_CLOCK_SKEW_SECONDS || expiresAtSec <= nowSec) {
        return null;
      }
      return {
        companyId,
        agentId,
        connectionId,
        grantId,
        allowedModel,
        responsibleUserId,
        bindingMode,
        issuedAtSec,
        expiresAtSec,
        jti,
      };
    } catch {
      return null;
    }
  }

  async function defaultRevalidateAccess(
    db: Db,
    tokenRecord: SignedPaperclipAiProxyToken,
    probeAllowance?: { allowUninstalledPersonal: boolean; allowUninstalledShared: boolean },
  ): Promise<void> {
    const [agentRow] = await db
      .select({ id: agents.id })
      .from(agents)
      .where(
        and(
          eq(agents.id, tokenRecord.agentId),
          eq(agents.companyId, tokenRecord.companyId),
          ne(agents.status, "terminated"),
        ),
      )
      .limit(1);
    if (!agentRow) {
      throw new HttpError(401, "Paperclip AI agent is no longer active", {
        code: "paperclip_ai_connection_revoked",
      });
    }

    const binding: AiConnectionBinding =
      tokenRecord.bindingMode === "responsible_user"
        ? {
            provider: "paperclip",
            method: "api_key",
            mode: "responsible_user",
          }
        : {
            provider: "paperclip",
            method: "api_key",
            mode: tokenRecord.bindingMode,
            connectionId: tokenRecord.connectionId,
            grantId: tokenRecord.grantId,
          };

    const selection = await aiConnectionService(db).select({
      companyId: tokenRecord.companyId,
      userId: tokenRecord.responsibleUserId,
      agentId: tokenRecord.agentId,
      adapterType: "opencode_local",
      model: `paperclip/${tokenRecord.allowedModel}`,
      ...(probeAllowance?.allowUninstalledPersonal ? { allowUninstalledPersonal: true } : {}),
      ...(probeAllowance?.allowUninstalledShared ? { allowUninstalledShared: true } : {}),
      binding,
    });

    const metadata = aiConnectionMetadataSchema.safeParse(selection.connection.config.ai);
    if (
      selection.connection.id !== tokenRecord.connectionId ||
      selection.grant.id !== tokenRecord.grantId ||
      !metadata.success ||
      metadata.data.provider !== "paperclip" ||
      metadata.data.routing?.kind !== "paperclip"
    ) {
      throw new HttpError(401, "Paperclip AI connection is no longer valid", {
        code: "paperclip_ai_connection_revoked",
      });
    }
  }

  const revalidateAccess = opts.revalidateAccess ?? defaultRevalidateAccess;

  async function isFeatureEnabled(db: Db): Promise<boolean> {
    const experimental = await instanceSettingsService(db, { runtimeEnv: env }).getExperimental();
    return experimental.enablePaperclipAi === true;
  }

  async function fetchConfigFromCloud(forceRefresh = false): Promise<PaperclipAiConfig> {
    if (!forceRefresh && cached && now() - cached.fetchedAtMs < CONFIG_TTL_MS) {
      return cached.config;
    }

    const context = getCloudStackContext(env);
    const cloudOrigin = context?.cloudOrigin;
    const stackId = context?.stackId;
    if (!cloudOrigin || !stackId) {
      const disabled: PaperclipAiConfig = { enabled: false, reason: "not_cloud_stack", models: [] };
      cached = { config: disabled, fetchedAtMs: now() };
      return disabled;
    }

    const pathname = "/v1/tenant/paperclip-ai/config";
    const headers = buildCloudStackEd25519Headers(env, "GET", pathname, stackId, now());
    if (!headers) {
      const disabled: PaperclipAiConfig = { enabled: false, reason: "signing_key_unconfigured", models: [] };
      cached = { config: disabled, fetchedAtMs: now() };
      return disabled;
    }

    if (inflightFetch) return inflightFetch;
    inflightFetch = (async () => {
      try {
        const url = new URL(pathname, cloudOrigin);
        const response = await fetchImpl(url, {
          method: "GET",
          headers,
          signal: AbortSignal.timeout(5_000),
        });
        if (!response.ok) {
          logger.warn(
            { status: response.status, stackId },
            "Paperclip AI config fetch returned non-OK status",
          );
          const unavailable: PaperclipAiConfig = { enabled: false, reason: "unavailable", models: [] };
          cached = { config: unavailable, fetchedAtMs: now() };
          return unavailable;
        }
        const payload = readJsonRecord(await response.json());
        if (payload.enabled !== true) {
          const disabled: PaperclipAiConfig = {
            enabled: false,
            reason: typeof payload.reason === "string" ? payload.reason : "feature_disabled",
            models: [],
          };
          cached = { config: disabled, fetchedAtMs: now() };
          return disabled;
        }
        const gatewayBaseUrl = validateGatewayBaseUrl(payload.gatewayBaseUrl);
        const models = parseCatalogModels(payload.models);
        const defaultModel =
          typeof payload.defaultModel === "string" && models.some((m) => m.id === payload.defaultModel)
            ? payload.defaultModel
            : models[0]?.id;
        if (!gatewayBaseUrl || models.length === 0 || !defaultModel) {
          const invalid: PaperclipAiConfig = { enabled: false, reason: "invalid_config", models: [] };
          cached = { config: invalid, fetchedAtMs: now() };
          return invalid;
        }
        const config: PaperclipAiConfig = {
          enabled: true,
          gatewayBaseUrl,
          defaultModel,
          models,
        };
        cached = { config, fetchedAtMs: now() };
        return config;
      } catch (err) {
        logger.warn(
          { err, stackId: context.stackId },
          "Paperclip AI config fetch failed; failing closed",
        );
        const unavailable: PaperclipAiConfig = { enabled: false, reason: "unavailable", models: [] };
        cached = { config: unavailable, fetchedAtMs: now() };
        return unavailable;
      } finally {
        inflightFetch = null;
      }
    })();

    return inflightFetch;
  }

  async function getConfig(
    db: Db,
    options: { forceRefresh?: boolean } = {},
  ): Promise<PaperclipAiConfig> {
    if (!(await isFeatureEnabled(db))) {
      return { enabled: false, reason: "feature_disabled", models: [] };
    }
    return fetchConfigFromCloud(options.forceRefresh === true);
  }

  async function getAvailability(
    db: Db,
    options: { forceRefresh?: boolean } = {},
  ): Promise<PaperclipAiAvailability> {
    const config = await getConfig(db, options);
    if (!config.enabled) {
      return { enabled: false, models: [] };
    }
    return {
      enabled: true,
      ...(config.defaultModel ? { defaultModel: config.defaultModel } : {}),
      models: config.models,
    };
  }

  async function prepareRuntime(
    db: Db,
    input: {
      companyId: string;
      agentId: string;
      connectionId: string;
      grantId: string;
      responsibleUserId: string | null;
      bindingMode: AiConnectionBinding["mode"];
      model?: string;
      allowUninstalledPersonal?: boolean;
      allowUninstalledShared?: boolean;
    },
  ): Promise<PreparedPaperclipAiRuntime> {
    const config = await getConfig(db);
    if (!config.enabled || !config.gatewayBaseUrl || !config.defaultModel) {
      throw unprocessable("Paperclip AI is not enabled on this workspace.", {
        code: "paperclip_ai_disabled",
        reason: config.reason,
      });
    }

    const requestedLogical = input.model?.trim()
      ? stripPaperclipModelPrefix(input.model)
      : config.defaultModel;
    if (!config.models.some((entry) => entry.id === requestedLogical)) {
      throw unprocessable(
        `Model "${input.model ?? requestedLogical}" is not available in the Paperclip AI catalog.`,
        {
          code: "paperclip_ai_model_not_allowed",
          requestedModel: requestedLogical,
          allowedModels: config.models.map((entry) => entry.id),
        },
      );
    }

    const isUninstalledProbe =
      input.allowUninstalledPersonal === true || input.allowUninstalledShared === true;
    const serverOrigin = (env.PAPERCLIP_API_URL?.trim() || "http://127.0.0.1:3100").replace(/\/+$/, "");
    const proxyUrl = `${serverOrigin}/api/internal/paperclip-ai/v1`;
    const signed = signProxyToken({
      companyId: input.companyId,
      agentId: input.agentId,
      connectionId: input.connectionId,
      grantId: input.grantId,
      allowedModel: requestedLogical,
      responsibleUserId: input.responsibleUserId,
      bindingMode: input.bindingMode,
      ...(isUninstalledProbe
        ? { ttlSeconds: Math.min(proxyTokenTtlSeconds, PROBE_PROXY_TOKEN_TTL_SECONDS) }
        : {}),
    });

    if (isUninstalledProbe) {
      pruneExpiredProbeAllowances();
      activeProbeAllowances.set(signed.jti, {
        allowUninstalledPersonal: input.allowUninstalledPersonal === true,
        allowUninstalledShared: input.allowUninstalledShared === true,
        expiresAtMs: signed.expiresAtMs,
      });
    }

    return {
      proxyUrl,
      token: signed.token,
      logicalModel: requestedLogical,
      routedModel: `paperclip/${requestedLogical}`,
      secretValues: [signed.token],
      release: () => {
        activeProbeAllowances.delete(signed.jti);
      },
    };
  }

  async function proxyRequest(
    req: IncomingMessage & { originalUrl?: string; url?: string; body?: unknown },
    res: ServerResponse,
    subpath: string,
    db?: Db,
  ): Promise<void> {
    const authHeader = typeof req.headers.authorization === "string" ? req.headers.authorization : "";
    const bearer = authHeader.startsWith("Bearer ") ? authHeader.slice("Bearer ".length).trim() : "";
    const tokenRecord = bearer ? verifyProxyToken(bearer) : null;
    if (!tokenRecord) {
      writeProxyJsonError(res, 401, "unauthorized", "Invalid or expired Paperclip AI proxy token");
      return;
    }

    const normalizedSubpath = subpath.replace(/^\/+/, "");
    const method = (req.method ?? "POST").toUpperCase();
    const allowedRoute =
      (method === "POST" && normalizedSubpath === "chat/completions") ||
      (method === "GET" && normalizedSubpath === "models");
    if (!allowedRoute) {
      writeProxyJsonError(res, 404, "unsupported_endpoint", "Unsupported Paperclip AI proxy endpoint");
      return;
    }

    if (db) {
      if (!(await isFeatureEnabled(db))) {
        writeProxyJsonError(res, 403, "paperclip_ai_disabled", "Paperclip AI is not enabled on this workspace");
        return;
      }

      try {
        pruneExpiredProbeAllowances();
        const probeAllowance = activeProbeAllowances.get(tokenRecord.jti);
        await revalidateAccess(
          db,
          tokenRecord,
          probeAllowance
            ? {
                allowUninstalledPersonal: probeAllowance.allowUninstalledPersonal,
                allowUninstalledShared: probeAllowance.allowUninstalledShared,
              }
            : undefined,
        );
      } catch (err) {
        if (err instanceof HttpError) {
          const code = (err.details as { code?: unknown } | undefined)?.code;
          if (code === AI_BILLING_POLICY_SUBSCRIPTION_ONLY_ERROR_CODE) {
            writeProxyJsonError(res, 403, AI_BILLING_POLICY_SUBSCRIPTION_ONLY_ERROR_CODE, err.message);
            return;
          }
          writeProxyJsonError(
            res,
            err.status === 403 ? 403 : 401,
            "paperclip_ai_connection_revoked",
            "Paperclip AI connection, grant, installation, or agent access is no longer active",
          );
          return;
        }
        logger.warn(
          { err, companyId: tokenRecord.companyId, agentId: tokenRecord.agentId },
          "Paperclip AI proxy access revalidation failed; failing closed",
        );
        writeProxyJsonError(
          res,
          503,
          "paperclip_ai_revalidation_unavailable",
          "Unable to verify Paperclip AI access",
        );
        return;
      }
    }

    const config = await fetchConfigFromCloud(false);
    if (!config.enabled || !config.gatewayBaseUrl) {
      writeProxyJsonError(res, 403, "paperclip_ai_disabled", "Paperclip AI is not enabled on this workspace");
      return;
    }
    if (!config.models.some((entry) => entry.id === tokenRecord.allowedModel)) {
      writeProxyJsonError(
        res,
        403,
        "model_not_allowed",
        `Model "${tokenRecord.allowedModel}" is no longer enabled in the Paperclip AI catalog`,
      );
      return;
    }

    let forwardBody: Buffer | undefined;
    if (method === "POST") {
      if (req.body !== undefined && req.body !== null) {
        const serialized = typeof req.body === "string" ? req.body : JSON.stringify(req.body);
        forwardBody = Buffer.from(serialized, "utf8");
      } else {
        const chunks: Buffer[] = [];
        let total = 0;
        for await (const chunk of req) {
          const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
          total += buf.length;
          if (total > MAX_PROXY_REQUEST_BYTES) {
            writeProxyJsonError(res, 413, "payload_too_large", "Request body too large");
            return;
          }
          chunks.push(buf);
        }
        forwardBody = Buffer.concat(chunks);
      }

      if (forwardBody.length === 0) {
        writeProxyJsonError(res, 400, "invalid_json", "Request body is required");
        return;
      }

      try {
        const parsed = readJsonRecord(JSON.parse(forwardBody.toString("utf8")));
        for (const field of DISALLOWED_GATEWAY_OVERRIDE_FIELDS) {
          if (Object.hasOwn(parsed, field) && parsed[field] !== undefined) {
            writeProxyJsonError(
              res,
              400,
              "gateway_override_not_allowed",
              `Request field "${field}" is not allowed on Paperclip AI`,
            );
            return;
          }
        }
        const requestedModel =
          typeof parsed.model === "string" && parsed.model.trim()
            ? stripPaperclipModelPrefix(parsed.model)
            : "";
        if (requestedModel !== tokenRecord.allowedModel) {
          writeProxyJsonError(
            res,
            403,
            "model_not_allowed",
            `Paperclip AI session is restricted to ${tokenRecord.allowedModel}`,
          );
          return;
        }
      } catch {
        writeProxyJsonError(res, 400, "invalid_json", "Invalid JSON payload");
        return;
      }
    }

    const context = getCloudStackContext(env);
    if (!context?.stackId) {
      writeProxyJsonError(res, 502, "cloud_context_missing", "Cloud stack identity is unavailable");
      return;
    }

    const upstreamUrl = new URL(`${config.gatewayBaseUrl}/${normalizedSubpath}`);
    const cloudAuthHeaders = buildCloudStackEd25519Headers(
      env,
      method,
      upstreamUrl.pathname,
      context.stackId,
      now(),
    );
    if (!cloudAuthHeaders) {
      writeProxyJsonError(res, 502, "cloud_signing_unconfigured", "Cloud stack signing key is unavailable");
      return;
    }

    const upstreamAbort = new AbortController();
    const onClientClose = () => {
      if (!res.writableEnded) {
        upstreamAbort.abort();
      }
    };
    res.on("close", onClientClose);

    try {
      let upstream: Response;
      try {
        upstream = await fetchImpl(upstreamUrl, {
          method,
          headers: {
            ...cloudAuthHeaders,
            accept: typeof req.headers.accept === "string" ? req.headers.accept : "application/json",
            "x-paperclip-company-id": tokenRecord.companyId,
            "x-paperclip-agent-id": tokenRecord.agentId,
            ...(forwardBody ? { "content-type": "application/json" } : {}),
          },
          ...(forwardBody ? { body: new Uint8Array(forwardBody) } : {}),
          redirect: "manual",
          signal: AbortSignal.any([upstreamAbort.signal, AbortSignal.timeout(PROXY_REQUEST_TIMEOUT_MS)]),
        });
      } catch (err) {
        if (upstreamAbort.signal.aborted || res.writableEnded) return;
        writeProxyJsonError(
          res,
          502,
          "upstream_unavailable",
          err instanceof Error ? err.message : "Failed to reach Paperclip AI gateway",
        );
        return;
      }

      if (upstream.status >= 300 && upstream.status < 400) {
        await upstream.body?.cancel().catch(() => {});
        writeProxyJsonError(res, 502, "upstream_redirect_rejected", "Paperclip AI gateway returned an unsupported redirect");
        return;
      }

      res.statusCode = upstream.status;
      const contentType = upstream.headers.get("content-type");
      if (contentType) res.setHeader("content-type", contentType);
      const retryAfter = upstream.headers.get("retry-after");
      if (retryAfter) res.setHeader("retry-after", retryAfter);
      const requestId = upstream.headers.get("x-request-id");
      if (requestId) res.setHeader("x-request-id", requestId);
      res.setHeader("cache-control", "no-store");

      if (upstream.body) {
        try {
          const nodeStream = Readable.fromWeb(upstream.body as unknown as NodeReadableStream);
          await pipelineToResponse(nodeStream, res);
        } catch (err) {
          if (!upstreamAbort.signal.aborted && !res.writableEnded) {
            throw err;
          }
        }
      } else {
        res.end(await upstream.text());
      }
    } finally {
      res.off("close", onClientClose);
    }
  }

  return {
    isFeatureEnabled,
    getConfig,
    getAvailability,
    prepareRuntime,
    proxyRequest,
    _resetForTests: () => {
      cached = null;
      inflightFetch = null;
      activeProbeAllowances.clear();
    },
  };
}

export type PaperclipAiController = ReturnType<typeof createPaperclipAiController>;

let defaultController: PaperclipAiController | null = null;

export function setDefaultPaperclipAiController(controller: PaperclipAiController): void {
  defaultController = controller;
}

export function getDefaultPaperclipAiController(): PaperclipAiController {
  if (!defaultController) {
    defaultController = createPaperclipAiController();
  }
  return defaultController;
}
