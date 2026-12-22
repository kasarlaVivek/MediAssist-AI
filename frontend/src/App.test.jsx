// @vitest-environment jsdom
import React from 'react'
import { afterEach, describe, it, expect, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import App from './App'

const healthy = {
  ok: true,
  json: async () => ({ status: 'ok', phase: 0, environment: 'development' }),
}

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('development connection screen', () => {
  it('requests the configured API and displays a verified connection', async () => {
    const fetch = vi.fn().mockResolvedValue(healthy)
    vi.stubGlobal('fetch', fetch)
    render(<App />)
    expect(await screen.findByText('Connected — API is healthy')).toBeTruthy()
    expect(fetch.mock.calls[0][0]).toMatch(/\/api\/health$/)
    expect(screen.getByText('Environment: development')).toBeTruthy()
  })

  it('reports connection failure and can retry successfully', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValueOnce(new Error('offline')).mockResolvedValue(healthy))
    render(<App />)
    expect(await screen.findByText(/Connection failed/)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Check again' }))
    expect(await screen.findByText('Connected — API is healthy')).toBeTruthy()
  })

  it('rejects an unexpected response instead of showing success', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, json: async () => ({ status: 'wrong' }) }))
    render(<App />)
    expect(await screen.findByText(/Connection failed/)).toBeTruthy()
  })
})
