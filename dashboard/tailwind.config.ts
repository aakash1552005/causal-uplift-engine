import type { Config } from 'tailwindcss'

const config: Config = {
  content: [
    './src/pages/**/*.{js,ts,jsx,tsx,mdx}',
    './src/components/**/*.{js,ts,jsx,tsx,mdx}',
    './src/app/**/*.{js,ts,jsx,tsx,mdx}',
  ],
  theme: {
    extend: {
      fontFamily: {
        display: ['var(--font-cormorant)', 'Georgia', 'serif'],
        body: ['var(--font-jost)', 'system-ui', 'sans-serif'],
      },
      colors: {
        atelier: {
          obsidian: '#0A0A0A',
          alabaster: '#FAFAF8',
          cream: '#F5F0E8',
          card: '#FFFFFF',
          border: '#E8E5DF',
          charcoal: '#2C2C2C',
          slate: '#595959',
          gold: '#C9A84C',
          'gold-light': '#E8D5A3',
          'gold-text': '#7A5E14',
          emerald: '#1B6148',
          'emerald-tint': '#EDF7F2',
          terracotta: '#A83F30',
          'terracotta-tint': '#FBEFED',
        },
      },
      transitionTimingFunction: {
        editorial: 'cubic-bezier(0.25, 0.46, 0.45, 0.94)',
      },
    },
  },
  plugins: [],
}

export default config
