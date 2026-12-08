export type ThemeName = "dark-tech" | "light-clean" | "academic";

export type LayoutType =
  | "title"
  | "section"
  | "bullets"
  | "code"
  | "math"
  | "media"
  | "diagram"
  | "summary"
  | "keyframe";

export type TransitionType = "none" | "fade" | "slide" | "wipe";

export interface BeatCues {
  focus?: string;
  lines?: string | number[];
  [key: string]: unknown;
}

export interface Beat {
  index: number;
  startFrame: number;
  durationInFrames: number;
  text: string;
  audio: string | null;
  cues?: BeatCues;
}

export interface CodePayloadObject {
  language?: string;
  code?: string;
  content?: string;
  filename?: string;
}

export interface ScenePayload {
  markdown?: string;
  images?: Array<string | { src: string; alt?: string }>;
  code?: CodePayloadObject | string | null;
  math?: string[];
  mermaid?: string | null;
  bullets?: string[];
}

export interface SceneMeta {
  subtitle?: string;
  author?: string;
  badge?: string;
  chapter_num?: string | number;
  columns?: 1 | 2;
  icon_style?: string;
  filename?: string;
  highlight_lines?: Record<string, string> | string[];
  highlight_step?: number;
  caption?: string;
  zoom?: "none" | "in" | "center" | "pan";
  image_prompt?: string;
  direction?: string;
  scale?: number;
  variant?: "comparison" | "takeaways";
  keyframe_src?: string;
  fallback_image?: string;
  bg_transparent?: boolean;
  pause_ms?: number;
  duration_sec?: number;
  [key: string]: unknown;
}

export interface Scene {
  id: string;
  layout: LayoutType;
  title: string;
  transition?: TransitionType;
  startFrame: number;
  durationInFrames: number;
  pauseFrames?: number;
  meta?: SceneMeta;
  payload?: ScenePayload;
  beats: Beat[];
}

export interface Storyboard {
  schema_version: string;
  slug: string;
  title: string;
  fps: number;
  width: number;
  height: number;
  theme: ThemeName | string;
  bgm?: string | null;
  totalDurationInFrames: number;
  scenes: Scene[];
  [key: string]: unknown;
}

export interface ThemeTokens {
  name: ThemeName;
  bg: string;
  bgGradient: string;
  surface: string;
  surfaceElevated: string;
  border: string;
  text: string;
  textMuted: string;
  accent: string;
  accentSoft: string;
  accentSecondary: string;
  codeBg: string;
  codeHighlightBg: string;
  codeHighlightBorder: string;
  subtitleBg: string;
  subtitleText: string;
  fontSans: string;
  fontSerif: string;
  fontMono: string;
}

export interface ActiveBeatState {
  beatIndex: number;
  beat: Beat | null;
  beatProgress: number; // clamped 0..1
  inPause: boolean;
}

export interface SubtitleState {
  text: string;
  opacity: number;
  beatIndex: number;
}

export interface TransitionStyle {
  opacity: number;
  transform: string;
  clipPath?: string;
}
