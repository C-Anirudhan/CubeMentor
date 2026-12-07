import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const proxy = { '/api': { target: 'https://127.0.0.1:8443', secure: false, changeOrigin: true } }
export default defineConfig({
  plugins: [react()],
  server: { host: '127.0.0.1', port: 5173, strictPort: true, proxy },
  preview: { host: '127.0.0.1', port: 5173, strictPort: true, proxy },
  build: { target: 'es2022' },
  optimizeDeps: { exclude: ['cubing'] },
  worker: { format: 'es' },
})
