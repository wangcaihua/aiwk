import { describe, expect, it } from "vitest";
import type { Beat } from "./types";
import {
  parseHighlightLines,
  resolveActiveBeat,
  resolveSubtitle,
  resolveTheme,
  resolveTransition,
} from "./timing";

const sampleBeats: Beat[] = [
  {
    index: 0,
    startFrame: 0,
    durationInFrames: 60,
    text: "First beat narration",
    audio: null,
    cues: { focus: "#a" },
  },
  {
    index: 1,
    startFrame: 60,
    durationInFrames: 90,
    text: "Second beat narration",
    audio: "audio/b1.mp3",
    cues: { lines: "4-6" },
  },
  {
    index: 2,
    startFrame: 150,
    durationInFrames: 60,
    text: "Third beat narration",
    audio: null,
  },
];

describe("resolveActiveBeat", () => {
  it("returns beat 0 with progress 0 at frame 0", () => {
    const res = resolveActiveBeat(0, sampleBeats);
    expect(res.beatIndex).toBe(0);
    expect(res.beat?.text).toBe("First beat narration");
    expect(res.beatProgress).toBe(0);
    expect(res.inPause).toBe(false);
  });

  it("computes fractional progress within a beat", () => {
    const res = resolveActiveBeat(30, sampleBeats);
    expect(res.beatIndex).toBe(0);
    expect(res.beatProgress).toBeCloseTo(0.5, 5);
    expect(res.inPause).toBe(false);
  });

  it("transitions to beat 1 at its exact startFrame", () => {
    const res = resolveActiveBeat(60, sampleBeats);
    expect(res.beatIndex).toBe(1);
    expect(res.beatProgress).toBe(0);
    expect(res.inPause).toBe(false);
  });

  it("clamps to last beat with progress 1.0 during trailing pauseFrames", () => {
    const res = resolveActiveBeat(225, sampleBeats);
    expect(res.beatIndex).toBe(2);
    expect(res.beatProgress).toBe(1);
    expect(res.inPause).toBe(true);
  });

  it("clamps negative frames to beat 0 and progress 0", () => {
    const res = resolveActiveBeat(-10, sampleBeats);
    expect(res.beatIndex).toBe(0);
    expect(res.beatProgress).toBe(0);
  });

  it("handles empty beats array gracefully", () => {
    const res = resolveActiveBeat(15, []);
    expect(res.beatIndex).toBe(0);
    expect(res.beat).toBeNull();
    expect(res.beatProgress).toBe(0);
    expect(res.inPause).toBe(false);
  });
});

describe("resolveSubtitle", () => {
  it("returns empty text and 0 opacity when beats are empty", () => {
    const sub = resolveSubtitle(10, []);
    expect(sub.text).toBe("");
    expect(sub.opacity).toBe(0);
  });

  it("fades in at the beginning of a beat", () => {
    const start = resolveSubtitle(0, sampleBeats, 6);
    const midFade = resolveSubtitle(3, sampleBeats, 6);
    const full = resolveSubtitle(10, sampleBeats, 6);
    expect(start.text).toBe("First beat narration");
    expect(start.opacity).toBe(0);
    expect(midFade.opacity).toBeCloseTo(0.5, 5);
    expect(full.opacity).toBe(1);
  });

  it("fades out near the end of a beat", () => {
    const nearEnd = resolveSubtitle(57, sampleBeats, 6);
    expect(nearEnd.text).toBe("First beat narration");
    expect(nearEnd.opacity).toBeCloseTo(0.5, 5);
  });

  it("returns 0 opacity during trailing pause after last beat", () => {
    const pauseSub = resolveSubtitle(215, sampleBeats, 6);
    expect(pauseSub.opacity).toBe(0);
  });
});

describe("resolveTheme", () => {
  it("returns dark-tech tokens by default and for dark-tech", () => {
    const dark = resolveTheme("dark-tech");
    const fallback = resolveTheme("unknown-theme");
    expect(dark.name).toBe("dark-tech");
    expect(fallback.name).toBe("dark-tech");
    expect(dark.bg).toMatch(/^#/);
    expect(dark.accent).toMatch(/^#/);
  });

  it("returns light-clean tokens", () => {
    const light = resolveTheme("light-clean");
    expect(light.name).toBe("light-clean");
    expect(light.bg).not.toBe(resolveTheme("dark-tech").bg);
  });

  it("returns academic tokens with serif typography", () => {
    const academic = resolveTheme("academic");
    expect(academic.name).toBe("academic");
    expect(academic.fontSerif.length).toBeGreaterThan(0);
  });
});

describe("resolveTransition", () => {
  it("returns identity for none", () => {
    const t = resolveTransition("none", 0, 120, 12);
    expect(t.opacity).toBe(1);
    expect(t.transform).toBe("none");
  });

  it("fades in at start and fades out at end for fade transition", () => {
    const t0 = resolveTransition("fade", 0, 120, 10);
    const t5 = resolveTransition("fade", 5, 120, 10);
    const tMid = resolveTransition("fade", 60, 120, 10);
    const tEnd = resolveTransition("fade", 115, 120, 10);
    expect(t0.opacity).toBe(0);
    expect(t5.opacity).toBeCloseTo(0.5, 5);
    expect(tMid.opacity).toBe(1);
    expect(tEnd.opacity).toBeCloseTo(0.5, 5);
  });

  it("produces translateX transform for slide transition", () => {
    const t0 = resolveTransition("slide", 0, 120, 12);
    const tMid = resolveTransition("slide", 60, 120, 12);
    expect(t0.transform).toContain("translateX(");
    expect(t0.opacity).toBe(0);
    expect(tMid.transform).toBe("translateX(0px)");
    expect(tMid.opacity).toBe(1);
  });

  it("produces clipPath inset for wipe transition", () => {
    const t0 = resolveTransition("wipe", 0, 120, 12);
    const tMid = resolveTransition("wipe", 60, 120, 12);
    expect(t0.clipPath).toContain("inset(");
    expect(tMid.clipPath).toBe("inset(0% 0% 0% 0%)");
  });
});

describe("parseHighlightLines", () => {
  it("parses ranges and comma-separated line numbers", () => {
    const set = parseHighlightLines("3-5, 8, 10-11");
    expect(Array.from(set).sort((a, b) => a - b)).toEqual([3, 4, 5, 8, 10, 11]);
  });

  it("accepts number arrays", () => {
    const set = parseHighlightLines([2, 4, 6]);
    expect(set.has(4)).toBe(true);
    expect(set.has(5)).toBe(false);
  });

  it("returns empty set for undefined or empty input", () => {
    expect(parseHighlightLines(undefined).size).toBe(0);
    expect(parseHighlightLines("").size).toBe(0);
  });
});
