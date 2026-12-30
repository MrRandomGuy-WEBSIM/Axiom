FROM node:20-slim
WORKDIR /app
COPY runtime/package*.json ./
RUN npm install --omit=dev
COPY runtime/ ./
ENV PORT=7860
EXPOSE 7860
CMD ["npm", "start"]
