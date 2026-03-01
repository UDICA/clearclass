# ClearClass Frontend
# Multi-stage build: compile TypeScript + Vite, then serve with nginx.

# --- Build stage ---
FROM node:20-alpine AS builder

WORKDIR /app

# Install dependencies first — cached unless package files change
COPY package.json package-lock.json* ./
RUN npm ci

# Copy source and build
COPY . .
RUN npm run build


# --- Serve stage ---
FROM nginx:alpine

# Remove default nginx config
RUN rm /etc/nginx/conf.d/default.conf

# Custom nginx config: SPA routing + API proxy to the backend service
COPY nginx.conf /etc/nginx/conf.d/default.conf

# Copy built static assets
COPY --from=builder /app/dist /usr/share/nginx/html

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
