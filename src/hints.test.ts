import { HINT_BUDGET, buildHints, recentTexts, techWords, tokensIn } from "./hints";

describe("hints", () => {
  it("counts tokens conservatively: never fewer than Whisper's tokenizer would", () => {
    expect(tokensIn("homelab-compute")).toBeGreaterThanOrEqual(5);
    expect(tokensIn("AgentScreen.tsx")).toBe(2 + 2 + 1 + 1);
    expect(tokensIn("v0.1.5")).toBe(6);
    expect(tokensIn("")).toBe(0);
  });

  it("picks file, command and code words from the conversation, not plain English", () => {
    const words = techWords([
      "Restart the immich container with docker compose up -d --build",
      "Edited app/src/ui/Composer.tsx and withSaid() in voice.ts",
      "Looks good to me",
    ]);
    expect(words).toEqual(expect.arrayContaining(["Composer.tsx", "voice.ts", "--build"]));
    expect(words).not.toEqual(expect.arrayContaining(["Restart", "container", "Looks"]));
    // newest first
    expect(words.indexOf("voice.ts")).toBeLessThan(words.indexOf("--build"));
  });

  it("puts priority/machines last (most important), then folder, names/terms, and recent words before them", () => {
    const hints = buildHints({
      machines: ["homelab", "homelab-compute"],
      names: ["immich", "grafana"],
      folder: "/workspace/code/roar/",
      recent: ["see Composer.tsx"],
    });
    expect(hints).toBe("Composer.tsx, grafana, immich, roar, homelab-compute, homelab");

    const generic = buildHints({
      priority: ["RoarVoice"],
      terms: ["OpenCL", "Hexagon"],
      recent: ["check npu_encoder.cpp"],
    });
    expect(generic).toBe("npu_encoder.cpp, Hexagon, OpenCL, RoarVoice");
  });

  it("stays within Whisper's prompt budget, dropping the least important first", () => {
    const recent = [Array.from({ length: 300 }, (_, i) => `file${i}.tsx`).join(" ")];
    const hints = buildHints({ machines: ["homelab-compute"], folder: "~/code/roar", recent });
    expect(tokensIn(hints)).toBeLessThanOrEqual(HINT_BUDGET);
    expect(hints.endsWith("roar, homelab-compute")).toBe(true);
    expect(hints).toContain("file299.tsx");
    expect(hints).not.toContain("file0.tsx");
  });

  it("never lets control-token text through, and drops repeats", () => {
    expect(buildHints({ machines: ["<|endoftext|>", "homelab", "Homelab"] })).toBe("homelab, endoftext");
    expect(buildHints({})).toBe("");
  });

  it("reads recent rows' text and tool targets", () => {
    expect(
      recentTexts([
        { text: "hi" },
        { calls: [{ d: "npm test" }, { d: "voice.ts" }] },
      ]),
    ).toEqual(["hi", "npm test", "voice.ts"]);
  });
});
