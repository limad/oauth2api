# Node >= 22 is required at start (src/index.ts).
FROM node:22-alpine AS builder
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY tsconfig.json ./
COPY src/ src/
RUN npx tsc && npm prune --omit=dev

FROM node:22-alpine
WORKDIR /app
COPY --from=builder /app/dist dist/
COPY --from=builder /app/node_modules node_modules/
COPY package.json ./
# Run as the image's unprivileged `node` user; volumes keep its ownership.
RUN mkdir -p /data /config && chown node:node /data /config
USER node
EXPOSE 8317
VOLUME ["/data", "/config"]
ENV NODE_ENV=production
# config.yaml must set `host: 0.0.0.0` (default 127.0.0.1 is unreachable from outside the container)
# and `auth-dir: /data`.
CMD ["node", "dist/index.js", "--config=/config/config.yaml"]
