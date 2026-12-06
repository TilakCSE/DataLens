import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "DataLens — Guided data workspace",
  description: "Explore data quality, make charts, and train a tabular classifier with DataLens.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
