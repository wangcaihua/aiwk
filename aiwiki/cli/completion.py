"""Shell completion scripts, installer, and vault-rooted path autocompletion callbacks."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import typer

from aiwiki.cli.common import console, default_vault, echo_json, fail_cli
from aiwiki.errors import AiwikiError

SUPPORTED_SHELLS = ("bash", "zsh")
SEARCH_MODES = ("hybrid", "semantic", "keyword")
AGENT_HOOK_TARGETS = ("agy-global", "agy-workspace", "claude-global", "claude-workspace")
SESSION_FORMAT_CHOICES = ("agy", "claude", "plain")

BASH_COMPLETION_SCRIPT = r"""_aiwiki_compgen_words() {
    local cur="$1"
    shift
    local w
    for w in "$@"; do
        [[ "$w" == "$cur"* ]] && COMPREPLY+=("$w")
    done
}

_aiwiki_expand_tilde() {
    local p="$1"
    if [[ "$p" == "~" ]]; then
        _AIWIKI_TILDE_EXPANDED="$HOME"
    elif [[ "$p" == "~/"* ]]; then
        _AIWIKI_TILDE_EXPANDED="$HOME/${p#~/}"
    else
        _AIWIKI_TILDE_EXPANDED="$p"
    fi
}

_aiwiki_resolve_vault() {
    local limit=$((COMP_CWORD - 1))
    local i=1 tok nxt val=""
    while (( i <= limit )); do
        tok="${COMP_WORDS[i]}"
        case "$tok" in
            -V|--vault|-o|--output)
                if (( i + 1 <= limit )); then
                    nxt="${COMP_WORDS[i + 1]}"
                    if [[ "$nxt" == "=" ]]; then
                        if (( i + 2 <= limit )); then
                            val="${COMP_WORDS[i + 2]}"
                            i=$((i + 3))
                            continue
                        fi
                    else
                        val="$nxt"
                        i=$((i + 2))
                        continue
                    fi
                fi
                ;;
            --vault=*|--output=*)
                val="${tok#*=}"
                ;;
        esac
        i=$((i + 1))
    done

    if [[ -n "$val" ]]; then
        _aiwiki_expand_tilde "$val"
        _AIWIKI_VAULT_RESOLVED="$_AIWIKI_TILDE_EXPANDED"
        return 0
    fi
    if [[ -n "${AIWIKI_VAULT:-}" ]]; then
        _aiwiki_expand_tilde "$AIWIKI_VAULT"
        _AIWIKI_VAULT_RESOLVED="$_AIWIKI_TILDE_EXPANDED"
        return 0
    fi
    if [[ -n "${AIWIKI_VAULT_ROOT:-}" ]]; then
        _aiwiki_expand_tilde "$AIWIKI_VAULT_ROOT"
        _AIWIKI_VAULT_RESOLVED="$_AIWIKI_TILDE_EXPANDED"
        return 0
    fi

    local d="$PWD"
    while true; do
        if [[ -d "$d/.aiwiki" ]]; then
            _AIWIKI_VAULT_RESOLVED="$d"
            return 0
        fi
        [[ "$d" == "/" || -z "$d" ]] && break
        d="${d%/*}"
        [[ -z "$d" ]] && d="/"
    done
    _AIWIKI_VAULT_RESOLVED="wiki_out"
}

_aiwiki_complete_vault_paths() {
    local cur="$1"
    local include_files="$2"
    local subdir="${3:-}"

    [[ "$cur" == /* ]] && return 0
    local docs_root="$_AIWIKI_VAULT_RESOLVED/docs"
    [[ -d "$docs_root" ]] || return 0

    local base_dir="$docs_root"
    if [[ -n "$subdir" ]]; then
        local sub_tmp="$subdir" seg clean_sub=""
        while [[ -n "$sub_tmp" ]]; do
            if [[ "$sub_tmp" == */* ]]; then
                seg="${sub_tmp%%/*}"
                sub_tmp="${sub_tmp#*/}"
            else
                seg="$sub_tmp"
                sub_tmp=""
            fi
            [[ -z "$seg" ]] && continue
            [[ "$seg" == "." || "$seg" == ".." ]] && return 0
            clean_sub="${clean_sub:+$clean_sub/}$seg"
        done
        [[ -n "$clean_sub" ]] || return 0
        base_dir="$docs_root/$clean_sub"
        [[ -d "$base_dir" ]] || return 0
    fi

    local user_prefix="" rest="$cur"
    if [[ "$cur" == "./"* ]]; then
        user_prefix="./"
        rest="${cur#./}"
    elif [[ -z "$subdir" && "$cur" == "docs/"* ]]; then
        user_prefix="docs/"
        rest="${cur#docs/}"
    fi

    local rel_dir="" name_prefix="$rest" rel_prefix=""
    if [[ "$rest" == */* ]]; then
        rel_dir="${rest%/*}"
        name_prefix="${rest##*/}"
        rel_prefix="${rel_dir}/"
    fi

    local search_dir="$base_dir"
    if [[ -n "$rel_dir" ]]; then
        local tmp="$rel_dir" seg clean_rel=""
        while [[ -n "$tmp" ]]; do
            if [[ "$tmp" == */* ]]; then
                seg="${tmp%%/*}"
                tmp="${tmp#*/}"
            else
                seg="$tmp"
                tmp=""
            fi
            [[ -z "$seg" ]] && continue
            case "$seg" in
                .|..|.*|.obsidian|attachments|stylesheets|.git) return 0 ;;
            esac
            clean_rel="${clean_rel:+$clean_rel/}$seg"
        done
        [[ -n "$clean_rel" ]] && search_dir="$base_dir/$clean_rel"
    fi
    [[ -d "$search_dir" ]] || return 0

    local had_nullglob=0
    shopt -q nullglob && had_nullglob=1
    shopt -s nullglob

    local -a dirs=() files=()
    local entry name
    for entry in "$search_dir/$name_prefix"*; do
        name="${entry##*/}"
        [[ "$name" == .* ]] && continue
        if [[ -d "$entry" ]]; then
            case "$name" in
                .obsidian|attachments|stylesheets|.git) continue ;;
            esac
            dirs+=("${user_prefix}${rel_prefix}${name}/")
        elif [[ "$include_files" == "1" && -f "$entry" && "$name" == *.md ]]; then
            files+=("${user_prefix}${rel_prefix}${name}")
        fi
    done

    (( had_nullglob )) || shopt -u nullglob

    if (( ${#dirs[@]} )); then
        for entry in "${dirs[@]}"; do COMPREPLY+=("$entry"); done
    fi
    if (( ${#files[@]} )); then
        for entry in "${files[@]}"; do COMPREPLY+=("$entry"); done
    fi
}

_aiwiki_complete_media_buckets() {
    local cur="$1"
    local attach_dir="$_AIWIKI_VAULT_RESOLVED/docs/attachments"
    [[ -d "$attach_dir" ]] || return 0

    local had_nullglob=0
    shopt -q nullglob && had_nullglob=1
    shopt -s nullglob

    local entry name
    for entry in "$attach_dir/$cur"*; do
        name="${entry##*/}"
        [[ "$name" == .* ]] && continue
        [[ -d "$entry" ]] && COMPREPLY+=("$name")
    done

    (( had_nullglob )) || shopt -u nullglob
}

_aiwiki_complete_doc_sections() {
    local cur="$1"
    local raw_path="$2"
    [[ -n "$raw_path" ]] || return 0

    local rel="$raw_path"
    while [[ "$rel" == ./* ]]; do rel="${rel#./}"; done
    [[ "$rel" == "docs" ]] && return 0
    [[ "$rel" == docs/* ]] && rel="${rel#docs/}"
    [[ -z "$rel" || "$rel" == /* || "$rel" == *..* ]] && return 0

    local target="$_AIWIKI_VAULT_RESOLVED/docs/$rel"
    [[ -f "$target" ]] || return 0

    local -a h_levels=() h_titles=()
    local line trimmed stripped hashes level rest_h
    local lineno=0 in_fm=0 in_fence=0 fence_char="" fence_len=0

    while IFS= read -r line || [[ -n "$line" ]]; do
        lineno=$((lineno + 1))
        line="${line%$'\r'}"
        stripped="$line"
        while [[ "$stripped" == " "* || "$stripped" == $'\t'* ]]; do
            stripped="${stripped#?}"
        done
        if (( lineno == 1 )) && [[ "$stripped" == "---" ]]; then
            in_fm=1
            continue
        fi
        if (( in_fm )); then
            [[ "$stripped" == "---" || "$stripped" == "..." ]] && in_fm=0
            continue
        fi

        local lead_trim="$line"
        if [[ "$lead_trim" == "   "* ]]; then
            lead_trim="${lead_trim#   }"
        elif [[ "$lead_trim" == "  "* ]]; then
            lead_trim="${lead_trim#  }"
        elif [[ "$lead_trim" == " "* ]]; then
            lead_trim="${lead_trim# }"
        fi

        if [[ "$lead_trim" == \`\`\`* || "$lead_trim" == "~~~"* ]]; then
            local fc="${lead_trim:0:1}"
            local fprefix="${lead_trim%%[!"$fc"]*}"
            local flen=${#fprefix}
            local frest="${lead_trim#"$fprefix"}"
            if (( !in_fence )); then
                if [[ "$fc" != "\`" || "$frest" != *\`* ]]; then
                    in_fence=1
                    fence_char="$fc"
                    fence_len=$flen
                    continue
                fi
            elif [[ "$fc" == "$fence_char" && $flen -ge $fence_len ]]; then
                local fcheck="$frest"
                while [[ "$fcheck" == " "* || "$fcheck" == $'\t'* ]]; do fcheck="${fcheck#?}"; done
                if [[ -z "$fcheck" ]]; then
                    in_fence=0
                    continue
                fi
            fi
        fi
        (( in_fence )) && continue

        if [[ "$stripped" == "#"* ]]; then
            hashes="${stripped%%[!#]*}"
            level=${#hashes}
            rest_h="${stripped#"$hashes"}"
            if (( level >= 1 && level <= 6 )) && [[ "$rest_h" == " "* || "$rest_h" == $'\t'* ]]; then
                while [[ "$rest_h" == " "* || "$rest_h" == $'\t'* ]]; do rest_h="${rest_h#?}"; done
                while [[ "$rest_h" == *" " || "$rest_h" == *$'\t' ]]; do rest_h="${rest_h%?}"; done
                if [[ -n "$rest_h" ]]; then
                    h_levels+=("$level")
                    h_titles+=("$rest_h")
                fi
            fi
        fi
    done < "$target"

    local n=${#h_levels[@]}
    (( n )) || return 0
    local single_top_h1=0
    (( n > 1 && h_levels[0] == 1 )) && single_top_h1=1

    local -a anc_levels=() anc_titles=() out_paths=()
    local idx k depth base_path cnt unique_path existing
    for (( idx = 0; idx < n; idx++ )); do
        level=${h_levels[idx]}
        rest_h="${h_titles[idx]}"
        depth=${#anc_levels[@]}
        while (( depth > 0 && anc_levels[depth - 1] >= level )); do
            unset 'anc_levels[depth - 1]'
            unset 'anc_titles[depth - 1]'
            depth=$((depth - 1))
        done
        anc_levels+=("$level")
        anc_titles+=("$rest_h")

        base_path=""
        depth=${#anc_levels[@]}
        for (( k = 0; k < depth; k++ )); do
            if (( single_top_h1 && k == 0 && anc_levels[k] == 1 )); then
                continue
            fi
            base_path="${base_path:+$base_path > }${anc_titles[k]}"
        done
        [[ -n "$base_path" ]] || base_path="$rest_h"

        cnt=1
        if (( ${#out_paths[@]} )); then
            for existing in "${out_paths[@]}"; do
                [[ "$existing" == "$base_path" || "$existing" == "$base_path ("*")" ]] && cnt=$((cnt + 1))
            done
        fi
        if (( cnt == 1 )); then
            unique_path="$base_path"
        else
            unique_path="$base_path ($cnt)"
        fi
        out_paths+=("$unique_path")
        (( single_top_h1 && idx == 0 && level == 1 )) && continue
        [[ "$unique_path" == "$cur"* ]] && COMPREPLY+=("$unique_path")
    done
}

_aiwiki_is_value_opt() {
    case "$1" in
        -V|--vault|-o|--output|-p|--prefix|--path|-m|--mode|-k|--top-k|--threshold|-s|--section|--slug|--shell|-l|--lines|-w|--workers|-d|--dir|-f|--file|--format|--content|--title|--frontmatter-json|--if-match|-b|--bucket|-t|--target|--rc-file)
            return 0
            ;;
    esac
    return 1
}

_aiwiki_completion() {
    COMPREPLY=()
    local cur="${COMP_WORDS[COMP_CWORD]:-}"
    local prev="" eq_prefix=""
    if (( COMP_CWORD >= 1 )); then
        prev="${COMP_WORDS[COMP_CWORD - 1]}"
    fi

    local prior_end=$((COMP_CWORD - 1))
    if [[ "$cur" == *=* && "$cur" == -* ]]; then
        prev="${cur%%=*}"
        eq_prefix="${prev}="
        cur="${cur#*=}"
    elif [[ "$cur" == "=" && "$prev" == -* ]]; then
        eq_prefix="="
        cur=""
    elif [[ "$prev" == "=" ]] && (( COMP_CWORD >= 2 )) && [[ "${COMP_WORDS[COMP_CWORD - 2]}" == -* ]]; then
        prev="${COMP_WORDS[COMP_CWORD - 2]}"
        prior_end=$((COMP_CWORD - 2))
    fi

    local cmd="" subcmd="" cmd_idx=0 i=1 tok
    while (( i <= prior_end )); do
        tok="${COMP_WORDS[i]}"
        case "$tok" in
            --*)
                if [[ "$tok" != *=* ]] && _aiwiki_is_value_opt "$tok"; then
                    if (( i + 1 <= prior_end )) && [[ "${COMP_WORDS[i + 1]}" == "=" ]]; then
                        i=$((i + 3))
                    else
                        i=$((i + 2))
                    fi
                    continue
                fi
                i=$((i + 1))
                continue
                ;;
            -*)
                if _aiwiki_is_value_opt "$tok"; then
                    if (( i + 1 <= prior_end )) && [[ "${COMP_WORDS[i + 1]}" == "=" ]]; then
                        i=$((i + 3))
                    else
                        i=$((i + 2))
                    fi
                    continue
                fi
                i=$((i + 1))
                continue
                ;;
            *)
                cmd="$tok"
                cmd_idx=$i
                break
                ;;
        esac
    done

    if [[ -z "$cmd" ]]; then
        if [[ -z "$eq_prefix" && "$cur" == -* ]]; then
            _aiwiki_compgen_words "$cur" --install-completion --show-completion --help
        elif [[ -z "$eq_prefix" ]]; then
            _aiwiki_compgen_words "$cur" catalog search outline read init index write lint vault session-start media hooks completion
        fi
    else
        local arg_start=$((cmd_idx + 1))
        case "$cmd" in
            media|hooks|completion)
                i=$arg_start
                while (( i <= prior_end )); do
                    tok="${COMP_WORDS[i]}"
                    if [[ "$tok" == -* ]]; then
                        i=$((i + 1))
                        continue
                    fi
                    subcmd="$tok"
                    arg_start=$((i + 1))
                    break
                done
                if [[ -z "$subcmd" ]]; then
                    if [[ "$cur" == -* ]]; then
                        _aiwiki_compgen_words "$cur" --help
                    else
                        case "$cmd" in
                            media) _aiwiki_compgen_words "$cur" put ;;
                            hooks) _aiwiki_compgen_words "$cur" install-agent uninstall-agent install uninstall status doctor ;;
                            completion) _aiwiki_compgen_words "$cur" bash zsh install ;;
                        esac
                    fi
                fi
                ;;
        esac

        if [[ "$cmd" != "media" && "$cmd" != "hooks" && "$cmd" != "completion" ]] || [[ -n "$subcmd" ]]; then
            local full_cmd="$cmd"
            [[ -n "$subcmd" ]] && full_cmd="$cmd $subcmd"

            local pos_count=0 first_pos="" dir_opt=""
            i=$arg_start
            while (( i <= prior_end )); do
                tok="${COMP_WORDS[i]}"
                case "$tok" in
                    -d=*|--dir=*)
                        dir_opt="${tok#*=}"
                        i=$((i + 1))
                        continue
                        ;;
                    -d|--dir)
                        if (( i + 1 <= prior_end )); then
                            if [[ "${COMP_WORDS[i + 1]}" == "=" ]]; then
                                (( i + 2 <= prior_end )) && dir_opt="${COMP_WORDS[i + 2]}"
                                i=$((i + 3))
                            else
                                dir_opt="${COMP_WORDS[i + 1]}"
                                i=$((i + 2))
                            fi
                        else
                            i=$((i + 1))
                        fi
                        continue
                        ;;
                    -*)
                        if [[ "$tok" != *=* ]] && _aiwiki_is_value_opt "$tok"; then
                            if (( i + 1 <= prior_end )) && [[ "${COMP_WORDS[i + 1]}" == "=" ]]; then
                                i=$((i + 3))
                            else
                                i=$((i + 2))
                            fi
                        else
                            i=$((i + 1))
                        fi
                        continue
                        ;;
                    *)
                        (( pos_count == 0 )) && first_pos="$tok"
                        pos_count=$((pos_count + 1))
                        i=$((i + 1))
                        ;;
                esac
            done

            _aiwiki_resolve_vault

            local handled_opt=0
            if [[ "$prev" == -* && "$prev" != --help && "$prev" != --json ]] && _aiwiki_is_value_opt "$prev"; then
                if [[ -n "$eq_prefix" ]] || [[ "$cur" != -* ]]; then
                    handled_opt=1
                    case "$prev" in
                        -V|--vault|-o|--output|-f|--file|--rc-file)
                            if [[ "$full_cmd" == "session-start" && ( "$prev" == "-f" || "$prev" == "--format" ) ]]; then
                                _aiwiki_compgen_words "$cur" agy claude plain
                            else
                                return 0
                            fi
                            ;;
                        --format)
                            [[ "$full_cmd" == "session-start" ]] && _aiwiki_compgen_words "$cur" agy claude plain
                            ;;
                        -p|--path|--prefix)
                            if [[ "$full_cmd" == "index" ]]; then
                                _aiwiki_complete_vault_paths "$cur" 1 ""
                            elif [[ "$full_cmd" == "catalog" || "$full_cmd" == "search" ]]; then
                                _aiwiki_complete_vault_paths "$cur" 0 ""
                            fi
                            ;;
                        -d|--dir)
                            [[ "$full_cmd" == "write" ]] && _aiwiki_complete_vault_paths "$cur" 0 ""
                            ;;
                        -s|--section|--slug|--shell)
                            if [[ "$full_cmd" == "read" && "$prev" != "--slug" && "$prev" != "--shell" ]]; then
                                _aiwiki_complete_doc_sections "$cur" "$first_pos"
                            elif [[ "$full_cmd" == "write" && "$prev" != "--section" && "$prev" != "--shell" ]]; then
                                _aiwiki_complete_vault_paths "$cur" 1 "$dir_opt"
                            elif [[ "$full_cmd" == "completion install" && "$prev" != "--section" && "$prev" != "--slug" ]]; then
                                _aiwiki_compgen_words "$cur" bash zsh
                            fi
                            ;;
                        -m|--mode)
                            [[ "$full_cmd" == "search" ]] && _aiwiki_compgen_words "$cur" hybrid semantic keyword
                            ;;
                        -b|--bucket)
                            [[ "$full_cmd" == "media put" ]] && _aiwiki_complete_media_buckets "$cur"
                            ;;
                        -t|--target)
                            if [[ "$full_cmd" == "hooks install-agent" || "$full_cmd" == "hooks uninstall-agent" ]]; then
                                _aiwiki_compgen_words "$cur" agy-global agy-workspace claude-global claude-workspace
                            fi
                            ;;
                    esac
                fi
            fi

            if (( !handled_opt )); then
                if [[ "$cur" == -* ]]; then
                    case "$full_cmd" in
                        catalog) _aiwiki_compgen_words "$cur" --vault -V --output -o --prefix -p --markdown --md --json --help ;;
                        search) _aiwiki_compgen_words "$cur" --vault -V --output -o --mode -m --prefix -p --top-k -k --threshold --explain --json --help ;;
                        outline) _aiwiki_compgen_words "$cur" --vault -V --output -o --auto-index --raw --json --help ;;
                        read) _aiwiki_compgen_words "$cur" --vault -V --output -o --section -s --lines -l --json --help ;;
                        init) _aiwiki_compgen_words "$cur" --vault -V --output -o --no-hooks --json --help ;;
                        index) _aiwiki_compgen_words "$cur" --vault -V --output -o --path -p --workers -w --full --dry-run --quiet -q --json --help ;;
                        write) _aiwiki_compgen_words "$cur" --vault -V --output -o --slug -s --dir -d --file -f --content --title --frontmatter-json --patch --if-match --no-index --json --help ;;
                        lint) _aiwiki_compgen_words "$cur" --vault -V --output -o --fix-links --json --help ;;
                        vault) _aiwiki_compgen_words "$cur" --vault -V --output -o --help ;;
                        session-start) _aiwiki_compgen_words "$cur" --vault -V --output -o --format -f --help ;;
                        "media put") _aiwiki_compgen_words "$cur" --vault -V --output -o --bucket -b --json --help ;;
                        "hooks install-agent") _aiwiki_compgen_words "$cur" --vault -V --output -o --target -t --json --help ;;
                        "hooks uninstall-agent") _aiwiki_compgen_words "$cur" --target -t --json --help ;;
                        "hooks install"|"hooks uninstall"|"hooks status"|"hooks doctor") _aiwiki_compgen_words "$cur" --vault -V --output -o --json --help ;;
                        "completion bash"|"completion zsh") _aiwiki_compgen_words "$cur" --help ;;
                        "completion install") _aiwiki_compgen_words "$cur" --shell -s --rc-file --json --help ;;
                    esac
                elif (( pos_count == 0 )); then
                    case "$full_cmd" in
                        outline|read) _aiwiki_complete_vault_paths "$cur" 1 "" ;;
                        write) _aiwiki_complete_vault_paths "$cur" 1 "$dir_opt" ;;
                        "media put") return 0 ;;
                    esac
                fi
            fi
        fi
    fi

    if [[ -n "$eq_prefix" ]] && (( ${#COMPREPLY[@]} )); then
        local idx
        for (( idx = 0; idx < ${#COMPREPLY[@]}; idx++ )); do
            COMPREPLY[idx]="${eq_prefix}${COMPREPLY[idx]}"
        done
    fi

    if [[ ${#COMPREPLY[@]} -eq 1 && ${COMPREPLY[0]} == */ ]]; then
        if type compopt >/dev/null 2>&1; then
            compopt -o nospace 2>/dev/null || true
        fi
    elif [[ ${#COMPREPLY[@]} -eq 1 ]]; then
        if ! type compopt >/dev/null 2>&1; then
            COMPREPLY[0]="${COMPREPLY[0]} "
        fi
    fi
    return 0
}

if type compopt >/dev/null 2>&1; then
    complete -o default -F _aiwiki_completion aiwiki
else
    complete -o default -o nospace -F _aiwiki_completion aiwiki
fi"""

ZSH_COMPLETION_SCRIPT = r"""#compdef aiwiki

_aiwiki_zsh_expand_tilde() {
  local p="$1"
  if [[ "$p" == "~" ]]; then
    REPLY="$HOME"
  elif [[ "$p" == "~/"* ]]; then
    REPLY="$HOME/${p#~/}"
  else
    REPLY="$p"
  fi
}

_aiwiki_zsh_resolve_vault() {
  local limit=$((CURRENT - 1))
  local i=2 tok nxt val=""
  while (( i <= limit )); do
    tok="${words[i]}"
    case "$tok" in
      -V|--vault|-o|--output)
        if (( i + 1 <= limit )); then
          nxt="${words[i + 1]}"
          if [[ "$nxt" == "=" && $((i + 2)) -le $limit ]]; then
            val="${words[i + 2]}"
            (( i += 3 ))
            continue
          fi
          val="$nxt"
          (( i += 2 ))
          continue
        fi
        ;;
      --vault=*|--output=*)
        val="${tok#*=}"
        ;;
    esac
    (( i += 1 ))
  done

  if [[ -n "$val" ]]; then
    _aiwiki_zsh_expand_tilde "$val"
    return 0
  fi
  if [[ -n "${AIWIKI_VAULT:-}" ]]; then
    _aiwiki_zsh_expand_tilde "$AIWIKI_VAULT"
    return 0
  fi
  if [[ -n "${AIWIKI_VAULT_ROOT:-}" ]]; then
    _aiwiki_zsh_expand_tilde "$AIWIKI_VAULT_ROOT"
    return 0
  fi

  local d="$PWD"
  while true; do
    if [[ -d "$d/.aiwiki" ]]; then
      REPLY="$d"
      return 0
    fi
    [[ "$d" == "/" || -z "$d" ]] && break
    d="${d:h}"
    [[ -z "$d" ]] && d="/"
  done
  REPLY="wiki_out"
}

_aiwiki_zsh_complete_vault_paths() {
  local cur="$1" include_files="$2" subdir="${3:-}" eq_prefix="${4:-}" vault="$5"
  [[ "$cur" == /* ]] && return 0
  local docs_root="$vault/docs"
  [[ -d "$docs_root" ]] || return 0

  local base_dir="$docs_root"
  if [[ -n "$subdir" ]]; then
    local seg clean_sub=""
    for seg in ${(s:/:)subdir}; do
      [[ -z "$seg" ]] && continue
      [[ "$seg" == "." || "$seg" == ".." ]] && return 0
      clean_sub="${clean_sub:+$clean_sub/}$seg"
    done
    [[ -n "$clean_sub" ]] || return 0
    base_dir="$docs_root/$clean_sub"
    [[ -d "$base_dir" ]] || return 0
  fi

  local user_prefix="" rest="$cur"
  if [[ "$cur" == "./"* ]]; then
    user_prefix="./"
    rest="${cur#./}"
  elif [[ -z "$subdir" && "$cur" == "docs/"* ]]; then
    user_prefix="docs/"
    rest="${cur#docs/}"
  fi

  local rel_dir="" name_prefix="$rest" rel_prefix=""
  if [[ "$rest" == */* ]]; then
    rel_dir="${rest%/*}"
    name_prefix="${rest##*/}"
    rel_prefix="${rel_dir}/"
  fi

  local search_dir="$base_dir"
  if [[ -n "$rel_dir" ]]; then
    local seg clean_rel=""
    for seg in ${(s:/:)rel_dir}; do
      [[ -z "$seg" ]] && continue
      case "$seg" in
        .|..|.*|.obsidian|attachments|stylesheets|.git) return 0 ;;
      esac
      clean_rel="${clean_rel:+$clean_rel/}$seg"
    done
    [[ -n "$clean_rel" ]] && search_dir="$base_dir/$clean_rel"
  fi
  [[ -d "$search_dir" ]] || return 0

  local -a dirs files
  local entry name
  for entry in "$search_dir/$name_prefix"*(N); do
    name="${entry:t}"
    [[ "$name" == .* ]] && continue
    if [[ -d "$entry" ]]; then
      case "$name" in
        .obsidian|attachments|stylesheets|.git) continue ;;
      esac
      dirs+=("${eq_prefix}${user_prefix}${rel_prefix}${name}/")
    elif [[ "$include_files" == "1" && -f "$entry" && "$name" == *.md ]]; then
      files+=("${eq_prefix}${user_prefix}${rel_prefix}${name}")
    fi
  done

  (( ${#dirs[@]} )) && compadd -Q -qS '' -a dirs
  (( ${#files[@]} )) && compadd -Q -a files
}

_aiwiki_zsh_complete_doc_sections() {
  setopt localoptions extended_glob
  local cur="$1" raw_path="$2" vault="$3"
  [[ -n "$raw_path" ]] || return 0
  local rel="$raw_path"
  while [[ "$rel" == ./* ]]; do rel="${rel#./}"; done
  [[ "$rel" == "docs" ]] && return 0
  [[ "$rel" == docs/* ]] && rel="${rel#docs/}"
  [[ -z "$rel" || "$rel" == /* || "$rel" == *..* ]] && return 0

  local target="$vault/docs/$rel"
  [[ -f "$target" ]] || return 0

  local -a h_levels h_titles
  local line stripped hashes level rest_h
  local lineno=0 in_fm=0 in_fence=0 fence_char="" fence_len=0
  while IFS= read -r line || [[ -n "$line" ]]; do
    (( lineno += 1 ))
    line="${line%$'\r'}"
    stripped="${line##[[:space:]]##}"
    if (( lineno == 1 )) && [[ "$stripped" == "---" ]]; then
      in_fm=1
      continue
    fi
    if (( in_fm )); then
      [[ "$stripped" == "---" || "$stripped" == "..." ]] && in_fm=0
      continue
    fi
    local lead_trim="${line/#(#b)(   |  | )/}"
    if [[ "$lead_trim" == \`\`\`* || "$lead_trim" == "~~~"* ]]; then
      local fc="${lead_trim[1]}"
      local fprefix="${lead_trim%%[^$fc]*}"
      local flen=${#fprefix}
      local frest="${lead_trim#$fprefix}"
      if (( !in_fence )); then
        if [[ "$fc" != "\`" || "$frest" != *\`* ]]; then
          in_fence=1
          fence_char="$fc"
          fence_len=$flen
          continue
        fi
      elif [[ "$fc" == "$fence_char" && $flen -ge $fence_len ]]; then
        [[ -z "${frest##[[:space:]]##}" ]] && { in_fence=0; continue; }
      fi
    fi
    (( in_fence )) && continue

    if [[ "$stripped" == "#"* ]]; then
      hashes="${stripped%%[^#]*}"
      level=${#hashes}
      rest_h="${stripped#$hashes}"
      if (( level >= 1 && level <= 6 )) && [[ "$rest_h" == [[:space:]]* ]]; then
        rest_h="${rest_h##[[:space:]]##}"
        rest_h="${rest_h%%[[:space:]]##}"
        if [[ -n "$rest_h" ]]; then
          h_levels+=("$level")
          h_titles+=("$rest_h")
        fi
      fi
    fi
  done < "$target"

  local n=${#h_levels[@]}
  (( n )) || return 0
  local single_top_h1=0
  (( n > 1 && h_levels[1] == 1 )) && single_top_h1=1

  local -a anc_levels anc_titles out_paths matches
  local idx k depth base_path cnt unique_path existing
  for (( idx = 1; idx <= n; idx++ )); do
    level=${h_levels[idx]}
    rest_h="${h_titles[idx]}"
    depth=${#anc_levels[@]}
    while (( depth > 0 && anc_levels[depth] >= level )); do
      anc_levels[$depth]=()
      anc_titles[$depth]=()
      (( depth -= 1 ))
    done
    anc_levels+=("$level")
    anc_titles+=("$rest_h")

    base_path=""
    depth=${#anc_levels[@]}
    for (( k = 1; k <= depth; k++ )); do
      (( single_top_h1 && k == 1 && anc_levels[k] == 1 )) && continue
      base_path="${base_path:+$base_path > }${anc_titles[k]}"
    done
    [[ -n "$base_path" ]] || base_path="$rest_h"

    cnt=1
    for existing in "${out_paths[@]}"; do
      [[ "$existing" == "$base_path" || "$existing" == "$base_path ("*")" ]] && (( cnt += 1 ))
    done
    unique_path=$([[ $cnt -eq 1 ]] && print -r -- "$base_path" || print -r -- "$base_path ($cnt)")
    out_paths+=("$unique_path")
    (( single_top_h1 && idx == 1 && level == 1 )) && continue
    [[ "$unique_path" == "$cur"* ]] && matches+=("$unique_path")
  done
  (( ${#matches[@]} )) && compadd -a matches
}

_aiwiki_zsh_is_value_opt() {
  case "$1" in
    -V|--vault|-o|--output|-p|--prefix|--path|-m|--mode|-k|--top-k|--threshold|-s|--section|--slug|--shell|-l|--lines|-w|--workers|-d|--dir|-f|--file|--format|--content|--title|--frontmatter-json|--if-match|-b|--bucket|-t|--target|--rc-file)
      return 0
      ;;
  esac
  return 1
}

_aiwiki_completion() {
  local cur="${words[CURRENT]:-}" prev="" eq_prefix=""
  (( CURRENT > 1 )) && prev="${words[CURRENT - 1]}"
  local prior_end=$((CURRENT - 1))

  if [[ "$cur" == *=* && "$cur" == -* ]]; then
    prev="${cur%%=*}"
    eq_prefix="${prev}="
    cur="${cur#*=}"
  fi

  local cmd="" subcmd="" cmd_idx=0 i=2 tok
  while (( i <= prior_end )); do
    tok="${words[i]}"
    if [[ "$tok" == -* ]]; then
      if [[ "$tok" != *=* ]] && _aiwiki_zsh_is_value_opt "$tok"; then
        (( i += 2 ))
      else
        (( i += 1 ))
      fi
      continue
    fi
    cmd="$tok"
    cmd_idx=$i
    break
  done

  if [[ -z "$cmd" ]]; then
    local -a root_cmds root_opts
    root_cmds=(
      'catalog:查看全局 L1 文档摘要目录'
      'search:L1 向量与 BM25 混合检索'
      'outline:查看 L2 文档骨架与 H3 摘要'
      'read:按章节或行号读取 L3 原文'
      'init:初始化 Obsidian Vault'
      'index:并行增量更新 L3->L2->L1 摘要索引'
      'write:写入或局部更新 Markdown'
      'lint:执行确定性 Markdown 健康检查'
      'vault:在 Obsidian 中打开 docs 目录'
      'session-start:输出 SessionStart 馆藏上下文'
      'media:媒体附件去重归档'
      'hooks:管理 Git 与 Agent 钩子'
      'completion:生成或安装 Shell 自动补全脚本'
    )
    root_opts=('--install-completion' '--show-completion' '--help')
    if [[ "$cur" == -* ]]; then
      compadd -a root_opts
    else
      _describe -t commands 'aiwiki commands' root_cmds
    fi
    return 0
  fi

  local arg_start=$((cmd_idx + 1))
  case "$cmd" in
    media|hooks|completion)
      i=$arg_start
      while (( i <= prior_end )); do
        tok="${words[i]}"
        [[ "$tok" == -* ]] && { (( i += 1 )); continue; }
        subcmd="$tok"
        arg_start=$((i + 1))
        break
      done
      if [[ -z "$subcmd" ]]; then
        if [[ "$cur" == -* ]]; then
          compadd -- --help
        else
          case "$cmd" in
            media) compadd -- put ;;
            hooks) compadd -- install-agent uninstall-agent install uninstall status doctor ;;
            completion) compadd -- bash zsh install ;;
          esac
        fi
        return 0
      fi
      ;;
  esac

  local full_cmd="$cmd"
  [[ -n "$subcmd" ]] && full_cmd="$cmd $subcmd"

  local pos_count=0 first_pos="" dir_opt=""
  i=$arg_start
  while (( i <= prior_end )); do
    tok="${words[i]}"
    case "$tok" in
      -d=*|--dir=*)
        dir_opt="${tok#*=}"
        (( i += 1 ))
        ;;
      -d|--dir)
        (( i + 1 <= prior_end )) && dir_opt="${words[i + 1]}"
        (( i += 2 ))
        ;;
      -*)
        if [[ "$tok" != *=* ]] && _aiwiki_zsh_is_value_opt "$tok"; then
          (( i += 2 ))
        else
          (( i += 1 ))
        fi
        ;;
      *)
        (( pos_count == 0 )) && first_pos="$tok"
        (( pos_count += 1 ))
        (( i += 1 ))
        ;;
    esac
  done

  local REPLY=""
  _aiwiki_zsh_resolve_vault
  local vault="$REPLY"

  if [[ "$prev" == -* && "$prev" != --help && "$prev" != --json ]] && _aiwiki_zsh_is_value_opt "$prev"; then
    if [[ -n "$eq_prefix" || "$cur" != -* ]]; then
      case "$prev" in
        -V|--vault|-o|--output)
          _files -/
          return 0
          ;;
        -f|--file|--rc-file)
          if [[ "$full_cmd" == "session-start" && "$prev" == "-f" ]]; then
            compadd -- agy claude plain
          else
            _files
          fi
          return 0
          ;;
        --format)
          [[ "$full_cmd" == "session-start" ]] && compadd -- agy claude plain
          return 0
          ;;
        -p|--path|--prefix)
          if [[ "$full_cmd" == "index" ]]; then
            _aiwiki_zsh_complete_vault_paths "$cur" 1 "" "$eq_prefix" "$vault"
          elif [[ "$full_cmd" == "catalog" || "$full_cmd" == "search" ]]; then
            _aiwiki_zsh_complete_vault_paths "$cur" 0 "" "$eq_prefix" "$vault"
          fi
          return 0
          ;;
        -d|--dir)
          [[ "$full_cmd" == "write" ]] && _aiwiki_zsh_complete_vault_paths "$cur" 0 "" "$eq_prefix" "$vault"
          return 0
          ;;
        -s|--section|--slug|--shell)
          if [[ "$full_cmd" == "read" && "$prev" != "--slug" && "$prev" != "--shell" ]]; then
            _aiwiki_zsh_complete_doc_sections "$cur" "$first_pos" "$vault"
          elif [[ "$full_cmd" == "write" && "$prev" != "--section" && "$prev" != "--shell" ]]; then
            _aiwiki_zsh_complete_vault_paths "$cur" 1 "$dir_opt" "$eq_prefix" "$vault"
          elif [[ "$full_cmd" == "completion install" && "$prev" != "--section" && "$prev" != "--slug" ]]; then
            compadd -- bash zsh
          fi
          return 0
          ;;
        -m|--mode)
          [[ "$full_cmd" == "search" ]] && compadd -- hybrid semantic keyword
          return 0
          ;;
        -b|--bucket)
          if [[ "$full_cmd" == "media put" && -d "$vault/docs/attachments" ]]; then
            local -a buckets
            local b
            for b in "$vault/docs/attachments/$cur"*(N/); do
              [[ "${b:t}" == .* ]] || buckets+=("${eq_prefix}${b:t}")
            done
            (( ${#buckets[@]} )) && compadd -a buckets
          fi
          return 0
          ;;
        -t|--target)
          if [[ "$full_cmd" == "hooks install-agent" || "$full_cmd" == "hooks uninstall-agent" ]]; then
            compadd -- agy-global agy-workspace claude-global claude-workspace
          fi
          return 0
          ;;
        *)
          return 0
          ;;
      esac
    fi
  fi

  if [[ "$cur" == -* ]]; then
    local -a opts
    case "$full_cmd" in
      catalog) opts=(--vault -V --output -o --prefix -p --markdown --md --json --help) ;;
      search) opts=(--vault -V --output -o --mode -m --prefix -p --top-k -k --threshold --explain --json --help) ;;
      outline) opts=(--vault -V --output -o --auto-index --raw --json --help) ;;
      read) opts=(--vault -V --output -o --section -s --lines -l --json --help) ;;
      init) opts=(--vault -V --output -o --no-hooks --json --help) ;;
      index) opts=(--vault -V --output -o --path -p --workers -w --full --dry-run --quiet -q --json --help) ;;
      write) opts=(--vault -V --output -o --slug -s --dir -d --file -f --content --title --frontmatter-json --patch --if-match --no-index --json --help) ;;
      lint) opts=(--vault -V --output -o --fix-links --json --help) ;;
      vault) opts=(--vault -V --output -o --help) ;;
      session-start) opts=(--vault -V --output -o --format -f --help) ;;
      "media put") opts=(--vault -V --output -o --bucket -b --json --help) ;;
      "hooks install-agent") opts=(--vault -V --output -o --target -t --json --help) ;;
      "hooks uninstall-agent") opts=(--target -t --json --help) ;;
      "hooks install"|"hooks uninstall"|"hooks status"|"hooks doctor") opts=(--vault -V --output -o --json --help) ;;
      "completion bash"|"completion zsh") opts=(--help) ;;
      "completion install") opts=(--shell -s --rc-file --json --help) ;;
    esac
    (( ${#opts[@]} )) && compadd -a opts
  elif (( pos_count == 0 )); then
    case "$full_cmd" in
      outline|read) _aiwiki_zsh_complete_vault_paths "$cur" 1 "" "" "$vault" ;;
      write) _aiwiki_zsh_complete_vault_paths "$cur" 1 "$dir_opt" "" "$vault" ;;
      "media put") _files ;;
    esac
  fi
}

if (( $+functions[compdef] )); then
  compdef _aiwiki_completion aiwiki
fi
if [[ "${funcstack[1]:-}" == "_aiwiki" ]]; then
  _aiwiki_completion "$@"
fi"""

completion_app = typer.Typer(help="生成或安装 Bash / Zsh 命令与 Vault 路径自动补全脚本。")


def resolve_completion_vault(ctx: typer.Context | None) -> Path:
    """Resolve vault root from CLI context `--vault/-o`, falling back to `default_vault()`."""
    if ctx is not None:
        raw = ctx.params.get("output")
        if isinstance(raw, Path):
            return raw.expanduser()
        if isinstance(raw, str) and raw.strip():
            return Path(raw).expanduser()
    return default_vault()


def _resolve_completion_base(docs_root: Path, subdir: str | None) -> Path | None:
    if not subdir:
        return docs_root
    from aiwiki.fs_utils import normalize_rel_path

    sub_clean = normalize_rel_path(subdir).strip("/")
    if not sub_clean or sub_clean == "." or ".." in sub_clean.split("/"):
        return None
    base_dir = (docs_root / sub_clean).resolve()
    if not base_dir.is_relative_to(docs_root) or not base_dir.is_dir():
        return None
    return base_dir


def _split_user_prefix(incomplete: str, *, allow_docs_prefix: bool) -> tuple[str, str]:
    if incomplete.startswith("./"):
        return "./", incomplete[2:]
    if allow_docs_prefix and incomplete.startswith("docs/"):
        return "docs/", incomplete[5:]
    return "", incomplete


def _resolve_search_dir(base_dir: Path, rel_dir: str) -> Path | None:
    if not rel_dir:
        return base_dir
    from aiwiki.fs_utils import IGNORED_DIRS

    parts = [p for p in rel_dir.split("/") if p]
    if any(p in (".", "..") or p in IGNORED_DIRS or p.startswith(".") for p in parts):
        return None
    search_dir = (base_dir / "/".join(parts)).resolve()
    if not search_dir.is_relative_to(base_dir) or not search_dir.is_dir():
        return None
    return search_dir


def complete_vault_paths(
    vault_root: Path | str,
    incomplete: str,
    *,
    include_files: bool = True,
    subdir: str | None = None,
) -> list[str]:
    """Return sorted directory (`dir/`) and `.md` candidates under `<vault>/docs/`."""
    if incomplete.startswith("/"):
        return []
    docs_root = (Path(vault_root).expanduser().resolve() / "docs").resolve()
    if not docs_root.is_dir():
        return []

    base_dir = _resolve_completion_base(docs_root, subdir)
    if base_dir is None:
        return []

    user_prefix, rest = _split_user_prefix(incomplete, allow_docs_prefix=(subdir is None))
    if "/" in rest:
        rel_dir, name_prefix = rest.rsplit("/", 1)
        rel_prefix = f"{rel_dir}/"
    else:
        rel_dir, name_prefix, rel_prefix = "", rest, ""

    search_dir = _resolve_search_dir(base_dir, rel_dir)
    if search_dir is None:
        return []

    from aiwiki.fs_utils import IGNORED_DIRS

    dirs: list[str] = []
    files: list[str] = []
    try:
        with os.scandir(search_dir) as entries:
            for entry in entries:
                name = entry.name
                if name.startswith(".") or not name.startswith(name_prefix):
                    continue
                if entry.is_dir():
                    if name not in IGNORED_DIRS:
                        dirs.append(f"{user_prefix}{rel_prefix}{name}/")
                elif include_files and entry.is_file() and name.endswith(".md"):
                    files.append(f"{user_prefix}{rel_prefix}{name}")
    except OSError:
        return []

    return [*sorted(dirs), *sorted(files)]


def complete_vault_doc_path(ctx: typer.Context, incomplete: str) -> list[str]:
    """Autocompletion callback for vault-rooted Markdown document and directory paths."""
    return complete_vault_paths(resolve_completion_vault(ctx), incomplete, include_files=True)


def complete_write_doc_path(ctx: typer.Context, incomplete: str) -> list[str]:
    """Autocompletion callback for `write` target paths, honoring optional `--dir`."""
    raw_dir = ctx.params.get("directory")
    subdir = raw_dir if isinstance(raw_dir, str) and raw_dir.strip() else None
    return complete_vault_paths(
        resolve_completion_vault(ctx),
        incomplete,
        include_files=True,
        subdir=subdir,
    )


def complete_vault_dir_path(ctx: typer.Context, incomplete: str) -> list[str]:
    """Autocompletion callback for vault-rooted directory prefixes."""
    return complete_vault_paths(resolve_completion_vault(ctx), incomplete, include_files=False)


def _extract_read_path(ctx: typer.Context) -> str | None:
    raw_path = ctx.params.get("path")
    if isinstance(raw_path, str) and raw_path.strip():
        return raw_path
    for arg in getattr(ctx, "args", None) or []:
        if isinstance(arg, str) and arg.strip() and not arg.startswith("-"):
            return arg
    return None


def complete_doc_section(ctx: typer.Context, incomplete: str) -> list[str]:
    """Autocompletion callback for `--section` on `aiwiki read <path>`."""
    raw_path = _extract_read_path(ctx)
    if not raw_path:
        return []
    try:
        from aiwiki.fs_utils import resolve_vault_doc_path
        from aiwiki.parsing import parse_document_tree

        target, rel_path = resolve_vault_doc_path(resolve_completion_vault(ctx), raw_path)
        if not target.is_file():
            return []
        tree = parse_document_tree(rel_path, target.read_text(encoding="utf-8"))
    except (AiwikiError, OSError, ValueError):
        return []

    return [
        node.heading_path
        for node in tree.headings
        if not (node.level == 1 and len(tree.headings) > 1 and node == tree.headings[0])
        and node.heading_path.startswith(incomplete)
    ]


def complete_media_bucket(ctx: typer.Context, incomplete: str) -> list[str]:
    """Autocompletion callback for existing `docs/attachments/<bucket>` directories."""
    attachments_dir = (resolve_completion_vault(ctx).resolve() / "docs" / "attachments").resolve()
    if not attachments_dir.is_dir():
        return []
    buckets: list[str] = []
    try:
        with os.scandir(attachments_dir) as entries:
            for entry in entries:
                if not entry.name.startswith(".") and entry.is_dir() and entry.name.startswith(incomplete):
                    buckets.append(entry.name)
    except OSError:
        return []
    return sorted(buckets)


def complete_search_mode(incomplete: str) -> list[str]:
    """Autocompletion callback for `aiwiki search --mode`."""
    return [m for m in SEARCH_MODES if m.startswith(incomplete)]


def complete_agent_target(incomplete: str) -> list[str]:
    """Autocompletion callback for `aiwiki hooks install-agent/uninstall-agent --target`."""
    return [t for t in AGENT_HOOK_TARGETS if t.startswith(incomplete)]


def complete_session_format(incomplete: str) -> list[str]:
    """Autocompletion callback for `aiwiki session-start --format`."""
    return [f for f in SESSION_FORMAT_CHOICES if f.startswith(incomplete)]


def complete_shell_name(incomplete: str) -> list[str]:
    """Autocompletion callback for `aiwiki completion install --shell`."""
    return [s for s in SUPPORTED_SHELLS if s.startswith(incomplete)]


def get_completion_script(shell: str) -> str:
    """Return the shell completion script for `bash` or `zsh`."""
    normalized = shell.strip().lower()
    if normalized == "bash":
        return BASH_COMPLETION_SCRIPT
    if normalized == "zsh":
        return ZSH_COMPLETION_SCRIPT
    raise ValueError(f"Unsupported shell {shell!r}; expected one of: {', '.join(SUPPORTED_SHELLS)}")


def detect_shell(default: str = "bash") -> str:
    """Detect user shell from `$SHELL`, defaulting to `bash` when unsupported or unset."""
    env_shell = os.environ.get("SHELL", "").strip()
    if env_shell:
        name = Path(env_shell).name.lower()
        if name in SUPPORTED_SHELLS:
            return name
    return default


def install_shell_completion(
    shell: str | None = None,
    *,
    home: Path | None = None,
    rc_file: Path | None = None,
) -> dict[str, Any]:
    """Write the completion script and ensure the shell rc file sources/loads it."""
    target_shell = shell.strip().lower() if shell else detect_shell()
    script = get_completion_script(target_shell)
    home_dir = (home or Path.home()).expanduser()

    if target_shell == "bash":
        script_path = home_dir / ".bash_completions" / "aiwiki.sh"
        rc_path = rc_file.expanduser() if rc_file else (home_dir / ".bashrc")
        rc_line = f'source "{script_path}"'
    else:
        script_path = home_dir / ".zfunc" / "_aiwiki"
        rc_path = rc_file.expanduser() if rc_file else (home_dir / ".zshrc")
        rc_line = "fpath+=~/.zfunc; autoload -Uz compinit; compinit"

    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(script + "\n", encoding="utf-8")

    rc_path.parent.mkdir(parents=True, exist_ok=True)
    existing_rc = rc_path.read_text(encoding="utf-8") if rc_path.is_file() else ""
    rc_updated = False
    if rc_line not in existing_rc:
        prefix = existing_rc if not existing_rc or existing_rc.endswith("\n") else existing_rc + "\n"
        rc_path.write_text(f"{prefix}{rc_line}\n", encoding="utf-8")
        rc_updated = True

    return {
        "shell": target_shell,
        "script_path": str(script_path),
        "rc_path": str(rc_path),
        "rc_updated": rc_updated,
    }


@completion_app.command("bash")
def completion_bash() -> None:
    """输出 Bash 自动补全脚本（兼容 macOS Bash 3.2 与 Bash 4+）。"""
    typer.echo(BASH_COMPLETION_SCRIPT)


@completion_app.command("zsh")
def completion_zsh() -> None:
    """输出 Zsh 自动补全脚本。"""
    typer.echo(ZSH_COMPLETION_SCRIPT)


@completion_app.command("install")
def completion_install(
    shell: Optional[str] = typer.Option(
        None,
        "--shell",
        "-s",
        autocompletion=complete_shell_name,
        help="目标 Shell：bash / zsh（默认自动读取 $SHELL）",
    ),
    rc_file: Optional[Path] = typer.Option(
        None,
        "--rc-file",
        help="自定义写入的 rc 配置文件路径（默认 ~/.bashrc 或 ~/.zshrc）",
    ),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """安装 Bash 或 Zsh 自动补全脚本并写入 shell 启动配置。"""
    try:
        res = install_shell_completion(shell=shell, rc_file=rc_file)
    except ValueError as exc:
        fail_cli(exc, json_out=json_out)

    if json_out:
        echo_json(res)
        return
    console.print(f"[green]已安装 {res['shell']} 自动补全脚本：[/green]{res['script_path']}")
    rc_note = "已写入" if res["rc_updated"] else "已存在配置"
    console.print(f"  [dim]{rc_note}：{res['rc_path']}[/dim]")
    console.print(f"  [dim]执行 `source {res['rc_path']}` 或重启终端即可生效。[/dim]")


def register_completion_commands(app: typer.Typer) -> None:
    """Register `completion` subcommands on `app`."""
    app.add_typer(completion_app, name="completion")
