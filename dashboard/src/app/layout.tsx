import type { Metadata } from 'next'
import '@fontsource/cormorant-garamond/400.css'
import '@fontsource/cormorant-garamond/400-italic.css'
import '@fontsource/cormorant-garamond/500.css'
import '@fontsource/cormorant-garamond/600.css'
import '@fontsource/jost/400.css'
import '@fontsource/jost/500.css'
import '@fontsource/jost/600.css'
import './globals.css'

export const metadata: Metadata = {
  title: 'Causal Engine — Uplift & Experimentation Workbench',
  description:
    'Target only the Persuadables. Unified A/B testing (SRM, CUPED/CUPAC, mSPRT) and cost-aware Doubly-Robust Causal Uplift decision workbench.',
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-atelier-alabaster font-body text-atelier-obsidian antialiased selection:bg-atelier-gold selection:text-atelier-obsidian">
        {children}
      </body>
    </html>
  )
}
