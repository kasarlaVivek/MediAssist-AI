import { useEffect, useState } from 'react'

const API_BASE = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')

export default function App() {
  const [state, setState] = useState({ type: 'checking' })
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort('timeout'), 5000)
    let active = true
    setState({ type: 'checking' })
    async function check() {
      try {
        const response = await fetch(`${API_BASE}/api/health`, { signal: controller.signal })
        if (!response.ok) throw new Error(`HTTP ${response.status}`)
        const data = await response.json()
        if (data.status !== 'ok' || data.phase !== 0) throw new Error('Unexpected health response')
        if (active) setState({ type: 'ok', data })
      } catch {
        if (active) setState({ type: 'error' })
      } finally {
        clearTimeout(timer)
      }
    }
    check()
    return () => { active = false; clearTimeout(timer); controller.abort() }
  }, [attempt])

  return (
    <main className="mx-auto flex min-h-screen max-w-3xl flex-col justify-center px-6 py-12">
      <p className="mb-3 text-sm font-semibold uppercase tracking-wider text-teal-700">Development setup · Phase 0</p>
      <h1 className="text-4xl font-bold tracking-tight sm:text-5xl">MediAssist AI</h1>
      <p className="mt-3 text-lg text-slate-600">Cancer medical image analysis using vision-language models</p>
      <section className="mt-8 rounded-2xl border border-teal-100 bg-white p-6 shadow-sm" aria-live="polite">
        <h2 className="text-lg font-semibold">Backend connection</h2>
        <p className="mt-2 text-sm text-slate-600 break-all">{API_BASE}/api/health</p>
        <p className={`mt-4 font-medium ${state.type === 'ok' ? 'text-teal-700' : state.type === 'error' ? 'text-red-700' : 'text-slate-600'}`}>
          {state.type === 'ok' ? 'Connected — API is healthy' : state.type === 'error' ? 'Connection failed — verify that FastAPI is running and CORS is configured.' : 'Checking connection…'}
        </p>
        {state.type === 'ok' && <p className="mt-2 text-sm text-slate-600">Environment: {state.data.environment}</p>}
        <button disabled={state.type === 'checking'} onClick={() => setAttempt(n => n + 1)} className="mt-5 rounded-lg bg-teal-800 px-4 py-2 text-sm font-medium text-white hover:bg-teal-700 disabled:opacity-50">Check again</button>
        <a className="ml-4 text-sm font-medium text-teal-800 underline" href={`${API_BASE}/docs`} target="_blank" rel="noreferrer">API docs</a>
      </section>
      <p className="mt-6 text-sm text-slate-600">Research use only. Image analysis and medical models are not implemented yet.</p>
    </main>
  )
}
