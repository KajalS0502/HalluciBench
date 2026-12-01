import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";
import { ThemeProvider } from "@/context/ThemeContext";
import Navbar from "@/components/Navbar";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "HalluciBench - SLM Hallucination Benchmarking Framework",
  description: "An evaluation and benchmarking framework for Small Language Models running Healthcare (MedQuAD) RAG tasks.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
      suppressHydrationWarning
    >
      <body className="min-h-full flex flex-col bg-background text-foreground transition-colors duration-200">
        <ThemeProvider>
          <Navbar />
          <main className="flex-1 w-full bg-grid-pattern bg-blend-normal">
            {children}
          </main>
          <footer className="w-full border-t border-border bg-card/50 py-6">
            <div className="mx-auto max-w-7xl px-4 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-muted-foreground sm:px-6 lg:px-8">
              <div>
                © 2026 HalluciBench Research Group. MIT License.
              </div>
              <div className="flex gap-4">
                <a href="/about" className="hover:text-foreground transition-colors">Methodology</a>
                <a href="/benchmark" className="hover:text-foreground transition-colors">Playground</a>
                <a href="/leaderboard" className="hover:text-foreground transition-colors">SLM Rankings</a>
              </div>
            </div>
          </footer>
        </ThemeProvider>
      </body>
    </html>
  );
}
