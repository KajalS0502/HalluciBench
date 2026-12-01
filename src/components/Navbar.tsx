"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useTheme } from "@/context/ThemeContext";
import { Moon, Sun, ShieldAlert, BarChart3, Info, BookOpen, Layers } from "lucide-react";
import { cn } from "@/lib/utils";
import { motion } from "framer-motion";

export default function Navbar() {
  const pathname = usePathname();
  const { theme, toggleTheme } = useTheme();

  const links = [
    { href: "/", label: "Overview", icon: BookOpen },
    { href: "/benchmark", label: "Playground", icon: Layers },
    { href: "/leaderboard", label: "Leaderboard", icon: BarChart3 },
    { href: "/about", label: "Methodology", icon: Info },
  ];

  return (
    <header className="sticky top-0 z-50 w-full border-b border-border bg-background/80 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
        
        {/* Logo */}
        <Link href="/" className="flex items-center gap-2.5 group">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-emerald-500/10 text-emerald-500 border border-emerald-500/20 group-hover:bg-emerald-500/20 group-hover:border-emerald-500/30 transition-all duration-200">
            <ShieldAlert className="h-5 w-5" />
          </div>
          <div className="flex flex-col">
            <span className="font-bold text-sm tracking-tight text-foreground sm:text-base">
              HalluciBench
            </span>
            <span className="text-[10px] text-muted-foreground font-mono leading-none">
              SLM EVAL FRAMEWORK
            </span>
          </div>
        </Link>

        {/* Navigation Links */}
        <nav className="hidden md:flex items-center gap-1">
          {links.map((link) => {
            const Icon = link.icon;
            const isActive = pathname === link.href;
            return (
              <Link
                key={link.href}
                href={link.href}
                className={cn(
                  "relative flex items-center gap-1.5 px-3.5 py-1.5 rounded-md text-sm font-medium transition-colors hover:text-foreground",
                  isActive ? "text-foreground font-semibold" : "text-muted-foreground"
                )}
              >
                {isActive && (
                  <motion.span
                    layoutId="activeNav"
                    className="absolute inset-0 bg-secondary rounded-md -z-10"
                    transition={{ type: "spring", stiffness: 380, damping: 30 }}
                  />
                )}
                <Icon className="h-4 w-4" />
                {link.label}
              </Link>
            );
          })}
        </nav>

        {/* Action Panel */}
        <div className="flex items-center gap-3">
          
          {/* Light/Dark Toggle */}
          <button
            onClick={toggleTheme}
            className="flex h-9 w-9 items-center justify-center rounded-md border border-border bg-card text-foreground hover:bg-secondary hover:text-foreground transition-all duration-200"
            aria-label="Toggle Theme"
          >
            {theme === "dark" ? (
              <Sun className="h-4 w-4 text-amber-500" />
            ) : (
              <Moon className="h-4 w-4 text-indigo-500" />
            )}
          </button>

          {/* Quick Benchmark CTA */}
          <Link
            href="/benchmark"
            className="hidden sm:inline-flex h-9 items-center justify-center rounded-md bg-foreground px-4 py-2 text-xs font-semibold text-background hover:bg-foreground/90 transition-all duration-200 shadow-sm"
          >
            Run Experiment
          </Link>

          {/* Mobile hamburger menu (fallback link since it is simple) */}
          <Link
            href="/benchmark"
            className="sm:hidden flex items-center justify-center h-9 w-9 rounded-md border border-border bg-card"
          >
            <Layers className="h-4 w-4" />
          </Link>

        </div>
      </div>
    </header>
  );
}
