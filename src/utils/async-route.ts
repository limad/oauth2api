import type { NextFunction, Request, Response } from "express";

type AsyncHandler = (req: Request, res: Response, next: NextFunction) => unknown;

// Express 4 does not catch a rejected promise from an async handler: under Node >= 15
// it becomes an unhandledRejection and stops the process. Route every rejection to
// Express' error chain instead, so one bad request cannot take the daemon down.
export function asyncRoute(fn: AsyncHandler) {
  return (req: Request, res: Response, next: NextFunction): void => {
    Promise.resolve()
      .then(() => fn(req, res, next))
      .catch(next);
  };
}

// Last error middleware: answers in JSON without stack traces, or closes a
// response already being streamed.
export function jsonErrorHandler(
  err: any,
  req: Request,
  res: Response,
  _next: NextFunction,
): void {
  // body-parser errors carry a 4xx status (413 too large, 400 bad JSON).
  const status =
    typeof err?.status === "number" && err.status >= 400 && err.status < 500
      ? err.status
      : 500;
  // A client's malformed or oversized body is not a daemon error: log 5xx only.
  if (status === 500) {
    console.error(`[error] ${req.method} ${req.path}: ${err?.message || String(err)}`);
  }
  if (res.headersSent) {
    res.end();
    return;
  }
  res.status(status).json({
    error: { message: status === 500 ? "Internal server error" : err?.message || "Bad request" },
  });
}
