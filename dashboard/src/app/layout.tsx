import type { Metadata } from 'next'
import { Cormorant_Garamond, Jost } from 'next/font/google'
import './globals.css'

const cormorant = Cormorant_Garamond({
  subsets: ['latin'],
  variable: '--font-cormorant',
  weight: ['400', '500', '600', '700'],
  style: ['normal', 'italic'],
  display: 'swap',
})

const jost = Jost({
  subsets: ['latin'],
  variable: '--font-jost',
  weight: ['300', '400', '500', '600'],
  display: 'swap',
})

export const metadata: Metadata = {
  title: 'Causal Engine — Uplift & Experimentation Workbench',
  description:
    'Target only the Persuadables. Unified A/B testing (SRM, CUPED/CUPAC, mSPRT) and cost-aware Doubly-Robust Causal Uplift decision workbench.',
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${cormorant.variable} ${jost.variable}`}>
      <body className="min-h-screen bg-atelier-alabaster font-body text-atelier-obsidian antialiased selection:bg-atelier-gold selection:text-atelier-obsidian">
        {children}
      </body>
    </html>
  )
}
