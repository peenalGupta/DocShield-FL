FROM node:18-alpine

WORKDIR /app

# Copy package files
COPY frontend/package.json frontend/package-lock.json* ./

# Install dependencies
RUN npm install

# Copy frontend code
COPY frontend/ ./

# Build the app
RUN npm run build

# Expose port
EXPOSE 3000

# Serve the app
CMD ["npm", "run", "preview", "--", "--host", "0.0.0.0", "--port", "3000"]

