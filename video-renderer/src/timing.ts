import type {
  ActiveBeatState,
  Beat,
  SubtitleState,
  ThemeName,
  ThemeTokens,
  TransitionStyle,
  TransitionType,
} from "./types";

const clamp = (val: number, min: number, max: number): number =>
  Math.min(max, Math.max(min, val));

const THEMES: Record<ThemeName, ThemeTokens> = {
  "dark-tech": {
    name: "dark-tech",
    bg: "#090d16",
    bgGradient:
      "radial-gradient(circle at 18% 15%, #16233b 0%, #0b1120 48%, #070a12 100%)",
    surface: "rgba(20, 29, 47, 0.85)",
    surfaceElevated: "rgba(30, 41, 66, 0.92)",
    border: "rgba(99, 149, 255, 0.22)",
    text: "#f1f5f9",
    textMuted: "#94a3b8",
    accent: "#38bdf8",
    accentSoft: "rgba(56, 189, 248, 0.16)",
    accentSecondary: "#a78bfa",
    codeBg: "#0d1321",
    codeHighlightBg: "rgba(56, 189, 248, 0.18)",
    codeHighlightBorder: "#38bdf8",
    subtitleBg: "rgba(7, 10, 18, 0.84)",
    subtitleText: "#f8fafc",
    fontSans:
      '"Inter", "PingFang SC", "Noto Sans SC", -apple-system, BlinkMacSystemFont, sans-serif',
    fontSerif: '"Georgia", "Noto Serif SC", serif',
    fontMono: '"JetBrains Mono", "Fira Code", "SF Mono", Menlo, monospace',
  },
  "light-clean": {
    name: "light-clean",
    bg: "#f8fafc",
    bgGradient:
      "linear-gradient(145deg, #ffffff 0%, #f1f5f9 55%, #e2e8f0 100%)",
    surface: "rgba(255, 255, 255, 0.92)",
    surfaceElevated: "#ffffff",
    border: "rgba(15, 23, 42, 0.12)",
    text: "#0f172a",
    textMuted: "#475569",
    accent: "#2563eb",
    accentSoft: "rgba(37, 99, 235, 0.1)",
    accentSecondary: "#7c3aed",
    codeBg: "#0f172a",
    codeHighlightBg: "rgba(59, 130, 246, 0.24)",
    codeHighlightBorder: "#60a5fa",
    subtitleBg: "rgba(15, 23, 42, 0.88)",
    subtitleText: "#f8fafc",
    fontSans:
      '"Inter", "PingFang SC", "Noto Sans SC", -apple-system, BlinkMacSystemFont, sans-serif',
    fontSerif: '"Georgia", "Noto Serif SC", serif',
    fontMono: '"JetBrains Mono", "Fira Code", "SF Mono", Menlo, monospace',
  },
  academic: {
    name: "academic",
    bg: "#faf7f2",
    bgGradient:
      "linear-gradient(160deg, #fcfaf6 0%, #f5efe4 60%, #ece4d5 100%)",
    surface: "rgba(255, 253, 248, 0.94)",
    surfaceElevated: "#fffdf8",
    border: "rgba(68, 56, 42, 0.18)",
    text: "#1e1b18",
    textMuted: "#5c5346",
    accent: "#9a3412",
    accentSoft: "rgba(154, 52, 18, 0.1)",
    accentSecondary: "#1d4ed8",
    codeBg: "#1e1b18",
    codeHighlightBg: "rgba(234, 88, 12, 0.22)",
    codeHighlightBorder: "#f97316",
    subtitleBg: "rgba(30, 27, 24, 0.88)",
    subtitleText: "#faf7f2",
    fontSans:
      '"Source Sans 3", "PingFang SC", "Noto Sans SC", -apple-system, sans-serif',
    fontSerif:
      '"Merriweather", "Source Serif 4", "Georgia", "Noto Serif SC", serif',
    fontMono: '"JetBrains Mono", "SF Mono", Menlo, monospace',
  },
};

export function resolveTheme(theme?: string): ThemeTokens {
  if (theme && theme in THEMES) {
    return THEMES[theme as ThemeName];
  }
  return THEMES["dark-tech"];
}

export function resolveActiveBeat(
  sceneFrame: number,
  beats: Beat[],
): ActiveBeatState {
  if (!beats || beats.length === 0) {
    return {
      beatIndex: 0,
      beat: null,
      beatProgress: 0,
      inPause: false,
    };
  }

  if (sceneFrame <= beats[0].startFrame) {
    return {
      beatIndex: beats[0].index ?? 0,
      beat: beats[0],
      beatProgress: 0,
      inPause: false,
    };
  }

  for (let i = 0; i < beats.length; i++) {
    const b = beats[i];
    const start = b.startFrame;
    const dur = Math.max(1, b.durationInFrames);
    const end = start + dur;
    if (sceneFrame >= start && sceneFrame < end) {
      return {
        beatIndex: b.index ?? i,
        beat: b,
        beatProgress: clamp((sceneFrame - start) / dur, 0, 1),
        inPause: false,
      };
    }
  }

  const last = beats[beats.length - 1];
  return {
    beatIndex: last.index ?? beats.length - 1,
    beat: last,
    beatProgress: 1,
    inPause: true,
  };
}

export function resolveSubtitle(
  sceneFrame: number,
  beats: Beat[],
  fadeFrames = 6,
): SubtitleState {
  if (!beats || beats.length === 0) {
    return { text: "", opacity: 0, beatIndex: -1 };
  }

  const active = resolveActiveBeat(sceneFrame, beats);
  if (!active.beat || active.inPause || !active.beat.text.trim()) {
    return { text: "", opacity: 0, beatIndex: active.beatIndex };
  }

  const start = active.beat.startFrame;
  const dur = Math.max(1, active.beat.durationInFrames);
  const localFrame = sceneFrame - start;
  const remaining = dur - localFrame;
  const effectiveFade = Math.min(fadeFrames, Math.floor(dur / 2));

  let opacity = 1;
  if (effectiveFade > 0) {
    if (localFrame < effectiveFade) {
      opacity = clamp(localFrame / effectiveFade, 0, 1);
    } else if (remaining < effectiveFade) {
      opacity = clamp(remaining / effectiveFade, 0, 1);
    }
  }

  return {
    text: active.beat.text,
    opacity,
    beatIndex: active.beatIndex,
  };
}

export function resolveTransition(
  transition: TransitionType | string | undefined,
  sceneFrame: number,
  durationInFrames: number,
  transitionFrames = 12,
): TransitionStyle {
  const mode = (transition ?? "fade") as TransitionType;
  if (mode === "none" || durationInFrames <= 1) {
    return { opacity: 1, transform: "none" };
  }

  const effective = Math.min(
    Math.max(1, transitionFrames),
    Math.floor(durationInFrames / 3),
  );
  if (effective <= 0) {
    return { opacity: 1, transform: "none" };
  }

  const inProgress = clamp(sceneFrame / effective, 0, 1);
  const outProgress = clamp(
    (durationInFrames - sceneFrame) / effective,
    0,
    1,
  );
  const alpha = Math.min(inProgress, outProgress);

  if (mode === "fade") {
    return {
      opacity: alpha,
      transform: "none",
    };
  }

  if (mode === "slide") {
    const enterOffset = (1 - inProgress) * 64;
    const exitOffset = (1 - outProgress) * -48;
    const offset = inProgress < 1 ? enterOffset : outProgress < 1 ? exitOffset : 0;
    return {
      opacity: alpha,
      transform: `translateX(${offset.toFixed(2)}px)`.replace("-0.00px", "0px").replace("0.00px", "0px"),
    };
  }

  if (mode === "wipe") {
    const rightInset = (1 - inProgress) * 100;
    const leftInset = (1 - outProgress) * 100;
    const clipPath =
      inProgress < 1
        ? `inset(0% ${rightInset.toFixed(1)}% 0% 0%)`
        : outProgress < 1
          ? `inset(0% 0% 0% ${leftInset.toFixed(1)}%)`
          : "inset(0% 0% 0% 0%)";
    return {
      opacity: 1,
      transform: "none",
      clipPath,
    };
  }

  return { opacity: alpha, transform: "none" };
}

export function parseHighlightLines(
  spec: string | number[] | undefined,
): Set<number> {
  const result = new Set<number>();
  if (!spec) {
    return result;
  }
  if (Array.isArray(spec)) {
    for (const n of spec) {
      if (Number.isInteger(n) && n > 0) {
        result.add(n);
      }
    }
    return result;
  }
  const parts = String(spec)
    .split(",")
    .map((p) => p.trim())
    .filter(Boolean);
  for (const part of parts) {
    const rangeMatch = part.match(/^(\d+)\s*-\s*(\d+)$/);
    if (rangeMatch) {
      const start = Number(rangeMatch[1]);
      const end = Number(rangeMatch[2]);
      const lo = Math.min(start, end);
      const hi = Math.max(start, end);
      for (let i = lo; i <= hi; i++) {
        result.add(i);
      }
    } else if (/^\d+$/.test(part)) {
      result.add(Number(part));
    }
  }
  return result;
}
