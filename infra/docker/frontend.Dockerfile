FROM node:22-alpine AS base

WORKDIR /app
COPY apps/frontend/package.json /app/package.json
RUN npm install

COPY apps/frontend /app

EXPOSE 5173
CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0", "--port", "5173"]
