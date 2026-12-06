import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  async rewrites() {
    if (process.env.NEXT_PUBLIC_DATALENS_HOSTED_DEMO !== "1") return [];
    const origin = process.env.DATALENS_HOSTED_API_URL;
    if (!origin) throw new Error("DATALENS_HOSTED_API_URL is required for the hosted demo.");

    return [{
      source: "/api/:path*",
      destination: origin.replace(/\/+$/, "") + "/api/:path*",
    }];
  },
};

export default nextConfig;
