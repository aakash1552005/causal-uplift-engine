export function formatSignedDollars(val: number, decimals = 0): string {
  const sign = val < 0 ? '-$' : '$'
  return `${sign}${Math.abs(val).toLocaleString(undefined, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })}`
}

export function formatDeltaDollars(val: number, decimals = 0): string {
  if (Math.abs(val) < 0.005) return '$0'
  const sign = val < 0 ? '-$' : '+$'
  return `${sign}${Math.abs(val).toLocaleString(undefined, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })}`
}
