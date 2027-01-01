export function formatSignedDollars(val: number, decimals = 0): string {
  const factor = 10 ** decimals
  const rounded = Math.round(val * factor) / factor
  if (Math.abs(rounded) === 0) {
    return decimals > 0 ? `$${(0).toFixed(decimals)}` : '$0'
  }
  const sign = rounded < 0 ? '-$' : '$'
  return `${sign}${Math.abs(rounded).toLocaleString(undefined, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })}`
}

export function formatDeltaDollars(val: number, decimals = 0): string {
  const factor = 10 ** decimals
  const rounded = Math.round(val * factor) / factor
  if (Math.abs(rounded) === 0) {
    return decimals > 0 ? `$${(0).toFixed(decimals)}` : '$0'
  }
  const sign = rounded < 0 ? '-$' : '+$'
  return `${sign}${Math.abs(rounded).toLocaleString(undefined, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })}`
}

export interface HeroKpiMetrics {
  causalRounded: number
  churnRounded: number
  dollarDeltaVsChurn: number
  pctDeltaVsChurn: number | null
}

export function computeHeroKpiMetrics(causalNet: number, churnNet: number): HeroKpiMetrics {
  const causalRounded = Math.round(causalNet)
  const churnRounded = Math.round(churnNet)
  const dollarDeltaVsChurn = causalRounded - churnRounded
  const pctDeltaVsChurn =
    churnRounded > 200 ? (dollarDeltaVsChurn / churnRounded) * 100 : null
  return { causalRounded, churnRounded, dollarDeltaVsChurn, pctDeltaVsChurn }
}
