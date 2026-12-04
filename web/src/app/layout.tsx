import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "DataLens — Guided data workspace",
  description: "A local workspace to understand, visualize, and train on tabular data.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
