import { PassThrough } from 'stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import { patchTurnState, resetTurnState } from '../app/turnStore.js'
import { StreamingAssistant } from '../components/streamingAssistant.js'
import { stripAnsi } from '../lib/text.js'

const renderFrame = (element: React.ReactElement) => {
  const stdout = new PassThrough()
  const stdin = new PassThrough()
  const stderr = new PassThrough()
  let output = ''

  Object.assign(stdout, { columns: 100, isTTY: false, rows: 20 })
  Object.assign(stdin, { isTTY: false })
  Object.assign(stderr, { isTTY: false })
  stdout.on('data', chunk => {
    output += chunk.toString()
  })

  const instance = renderSync(element, {
    patchConsole: false,
    stderr: stderr as NodeJS.WriteStream,
    stdin: stdin as NodeJS.ReadStream,
    stdout: stdout as NodeJS.WriteStream
  })

  instance.unmount()
  instance.cleanup()

  return stripAnsi(output)
}

describe('StreamingAssistant memory activity', () => {
  afterEach(() => resetTurnState())

  it('renders an activity-only live progress block', () => {
    patchTurnState({
      activity: [{ id: 1, text: 'jas0 recalled 2 memories · 31ms', tone: 'info' }]
    })

    const output = renderFrame(
      <StreamingAssistant
        cols={100}
        detailsMode="expanded"
        detailsModeCommandOverride
        prevMsg={{ role: 'user', text: 'Run Phase 2 smoke' }}
        progress={{ showProgressArea: true }}
        sections={{ activity: 'expanded' }}
      />
    )

    expect(output).toContain('Activity')
    expect(output).toContain('jas0 recalled 2 memories · 31ms')
  })

  it('keeps hidden informational activity layout-transparent', () => {
    patchTurnState({ streaming: 'Streaming answer' })

    const baseline = renderFrame(
      <StreamingAssistant
        cols={100}
        detailsMode="expanded"
        detailsModeCommandOverride
        prevMsg={{ role: 'assistant', text: 'Earlier answer' }}
        progress={{ showProgressArea: true }}
        sections={{ activity: 'hidden' }}
      />
    )

    resetTurnState()
    patchTurnState({
      activity: [{ id: 2, text: 'jas0 recalled 0 memories · 18ms', tone: 'info' }],
      streaming: 'Streaming answer'
    })

    const withHiddenActivity = renderFrame(
      <StreamingAssistant
        cols={100}
        detailsMode="expanded"
        detailsModeCommandOverride
        prevMsg={{ role: 'assistant', text: 'Earlier answer' }}
        progress={{ showProgressArea: true }}
        sections={{ activity: 'hidden' }}
      />
    )

    expect(withHiddenActivity).toBe(baseline)
  })

  it('renders warning activity as a backstop when details are hidden', () => {
    patchTurnState({
      activity: [{ id: 3, text: 'jas0 memory recall unavailable · timeout · 1000ms', tone: 'warn' }]
    })

    const output = renderFrame(
      <StreamingAssistant
        cols={100}
        detailsMode="hidden"
        detailsModeCommandOverride
        prevMsg={{ role: 'user', text: 'Run Phase 2 smoke' }}
        progress={{ showProgressArea: true }}
      />
    )

    expect(output).toContain('! jas0 memory recall unavailable · timeout · 1000ms')
  })
})
