import assert from 'node:assert/strict'
import test from 'node:test'
import {
  computeHeroKpiMetrics,
  formatDeltaDollars,
  formatSignedDollars,
} from './format'

test('formatSignedDollars avoids negative zero across precisions', () => {
  assert.equal(formatSignedDollars(-0.2, 0), '$0')
  assert.equal(formatSignedDollars(-0.001, 2), '$0.00')
  assert.equal(formatSignedDollars(2755), '$2,755')
  assert.equal(formatSignedDollars(-474), '-$474')
})

test('formatDeltaDollars prefixes sign cleanly and avoids negative zero', () => {
  assert.equal(formatDeltaDollars(-0.004, 2), '$0.00')
  assert.equal(formatDeltaDollars(-0.2, 0), '$0')
  assert.equal(formatDeltaDollars(3229), '+$3,229')
  assert.equal(formatDeltaDollars(-837), '-$837')
})

test('computeHeroKpiMetrics handles negative baseline and negative Criteo delta safely', () => {
  const hillstrom = computeHeroKpiMetrics(2755.2, -474.1)
  assert.equal(hillstrom.dollarDeltaVsChurn, 3229)
  assert.equal(hillstrom.pctDeltaVsChurn, null)

  const criteoPeak = computeHeroKpiMetrics(11071.4, 9440.1)
  assert.equal(criteoPeak.dollarDeltaVsChurn, 1631)
  assert.ok(criteoPeak.pctDeltaVsChurn !== null && criteoPeak.pctDeltaVsChurn > 17)

  const criteoPastPeak = computeHeroKpiMetrics(5959.2, 6796.1)
  assert.equal(criteoPastPeak.dollarDeltaVsChurn, -837)
  assert.ok(criteoPastPeak.pctDeltaVsChurn !== null && criteoPastPeak.pctDeltaVsChurn < -12)
})
