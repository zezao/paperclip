import { Router } from "express";
import type { Db } from "@paperclipai/db";
import {
  getDefaultPaperclipAiController,
  type PaperclipAiController,
} from "../services/paperclip-ai.js";

/**
 * Internal Paperclip AI reverse proxy mounted at `/api/internal/paperclip-ai`.
 * Authenticated strictly via HMAC-signed per-(company, agent, connection, grant, model)
 * bearer tokens, keeping stack Ed25519 signing keys on the Core server process
 * and upstream provider keys strictly on Paperclip Cloud.
 */
export function paperclipAiInternalProxyRoutes(
  controller: PaperclipAiController = getDefaultPaperclipAiController(),
  db?: Db,
) {
  const router = Router();

  router.all("/v1/*subpath", async (req, res) => {
    const rawSubpath = (req.params as Record<string, string | string[]>).subpath;
    const subpath = Array.isArray(rawSubpath) ? rawSubpath.join("/") : rawSubpath ?? "";
    await controller.proxyRequest(req, res, subpath, db);
  });

  return router;
}
