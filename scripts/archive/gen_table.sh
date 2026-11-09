#!/bin/bash

LOGDIR="${INTFER_BUILD_DIR:-$ROOT/build}/knob_sweep_20261102T100556Z"
OUTFILE="$LOGDIR/sweep_table.txt"

# Collect all unique combo labels from log files
declare -A combos
for logfile in "$LOGDIR"/*.log; do
  [ -f "$logfile" ] || continue
  base="$(basename "$logfile" _r1.log)"
  base="$(basename "$base" _r2.log)"
  base="$(basename "$base" _r3.log)"
  combos["$base"]=1
done

# Sort combos: BASELINE first, then rest
sorted_combos="BASELINE()"
for c in "${!combos[@]}"; do
  [ "$c" = "BASELINE()" ] && continue
  sorted_combos="$sorted_combos $c"
done

# Function to extract field from profile line
extract_field() {
  local line="$1" field="$2"
  local re
  case "$field" in
    kernel)   re='kernel=([0-9.]+)ms' ;;
    submit)   re='submit=([0-9.]+)ms' ;;
    waitblock)re='waitblock=([0-9.]+)ms' ;;
    rebuild)  re='rebuild=([0-9.]+)ms' ;;
    usm_write)re='usm_write=([0-9.]+)ms' ;;
    readback) re='readback=([0-9.]+)ms' ;;
    copy)     re='copy=([0-9.]+)ms' ;;
    nk)       re='nk=([0-9]+)' ;;
    nw)       re='nw=([0-9]+)' ;;
    nr)       re='nr=([0-9]+)' ;;
    *)        return 1 ;;
  esac
  [[ $line =~ $re ]] && printf '%s' "${BASH_REMATCH[1]}"
}

get_mex() {
  local log="$1"
  local mex
  mex="$(grep -a '\[xmx-attrib\]' "$log" | head -1 | sed -n 's/.*matrix_engines=\([a-z-]*\).*/\1/p')"
  [ -n "$mex" ] || mex="missing"
  printf '%s' "$mex"
}

{
echo "knob_sweep: model=/var/home/fra/data/models/intfer/Qwen3.8-27B-int2-v2.intifer rounds=3 build=${INTFER_BUILD_DIR:-$ROOT/build}"
echo "knobs: INTFER_WAVE_LAUNCH_FUSE:-,1|INTFER_DECODE1_WG:-,16|INTFER_XMX_WG:-,16|INTFER_LA_CONV_PREP_WG:-,64"
echo "baseline: "
echo
printf '%-34s %8s %8s %8s %8s %8s %8s %8s %8s %8s %8s %8s\n' \
  'combo' 'kernel' 'submit' 'waitblock' 'rebuild' 'usm_write' 'readback' 'copy' 'nk' 'nw' 'nr' 'matrix_engines'
printf '%-34s %8s %8s %8s %8s %8s %8s %8s %8s %8s %8s %8s\n' \
  '----------' '--------' '--------' '--------' '--------' '--------' '--------' '--------' '--------' '--------' '--------' '--------------'

for combo in $sorted_combos; do
  # Collect values across usable rounds
  declare -a k_vals s_vals wb_vals rb_vals uw_vals rb_vals cp_vals nk_vals nw_vals nr_vals mex_vals
  usable=0

  for round in 1 2 3; do
    logfile="$LOGDIR/${combo}_r${round}.log"
    [ -f "$logfile" ] || continue

    prof_line="$(grep -a '\[GPU profile @decode\]' "$logfile" | head -1)"
    [ -z "$prof_line" ] && continue

    k_vals+=("$(extract_field "$prof_line" kernel)")
    s_vals+=("$(extract_field "$prof_line" submit)")
    wb_vals+=("$(extract_field "$prof_line" waitblock)")
    rb_vals+=("$(extract_field "$prof_line" rebuild)")
    uw_vals+=("$(extract_field "$prof_line" usm_write)")
    rbc_vals+=("$(extract_field "$prof_line" readback)")
    cp_vals+=("$(extract_field "$prof_line" copy)")
    nk_vals+=("$(extract_field "$prof_line" nk)")
    nw_vals+=("$(extract_field "$prof_line" nw)")
    nr_vals+=("$(extract_field "$prof_line" nr)")
    mex_vals+=("$(get_mex "$logfile")")
    usable=$((usable + 1))
  done

  if [ "$usable" -eq 0 ]; then
    printf '%-34s %8s %8s %8s %8s %8s %8s %8s %8s %8s %8s %8s\n' "$combo" '-' '-' '-' '-' '-' '-' '-' '-' '-' '-' '-'
    continue
  fi

  # Compute medians
  k_med="$(printf '%s\n' "${k_vals[@]}" | sort -n | awk '{a[NR]=$1} END{print a[int(NR/2)+1]}')"
  s_med="$(printf '%s\n' "${s_vals[@]}" | sort -n | awk '{a[NR]=$1} END{print a[int(NR/2)+1]}')"
  wb_med="$(printf '%s\n' "${wb_vals[@]}" | sort -n | awk '{a[NR]=$1} END{print a[int(NR/2)+1]}')"
  rb_med="$(printf '%s\n' "${rb_vals[@]}" | sort -n | awk '{a[NR]=$1} END{print a[int(NR/2)+1]}')"
  uw_med="$(printf '%s\n' "${uw_vals[@]}" | sort -n | awk '{a[NR]=$1} END{print a[int(NR/2)+1]}')"
  rbc_med="$(printf '%s\n' "${rbc_vals[@]}" | sort -n | awk '{a[NR]=$1} END{print a[int(NR/2)+1]}')"
  cp_med="$(printf '%s\n' "${cp_vals[@]}" | sort -n | awk '{a[NR]=$1} END{print a[int(NR/2)+1]}')"

  nk_first="${nk_vals[0]}"
  nw_first="${nw_vals[0]}"
  nr_first="${nr_vals[0]}"
  mex_first="${mex_vals[0]}"

  printf '%-34s %8s %8s %8s %8s %8s %8s %8s %8s %8s %8s %8s\n' \
    "$combo" "$k_med" "$s_med" "$wb_med" "$rb_med" "$uw_med" "$rbc_med" "$cp_med" "$nk_first" "$nw_first" "$nr_first" "$mex_first"

  # Spread-floor deltas vs baseline
  if [ "$combo" != "BASELINE()" ] && [ "$usable" -ge 2 ]; then
    # Get baseline values
    declare -a bk_vals bs_vals bwb_vals brb_vals buw_vals brbc_vals bcp_vals
    bused=0
    for r in 1 2 3; do
      blog="$LOGDIR/BASELINE()_r${r}.log"
      [ -f "$blog" ] || continue
      bprof="$(grep -a '\[GPU profile @decode\]' "$blog" | head -1)"
      [ -z "$bprof" ] && continue
      bk_vals+=("$(extract_field "$bprof" kernel)")
      bs_vals+=("$(extract_field "$bprof" submit)")
      bwb_vals+=("$(extract_field "$bprof" waitblock)")
      brb_vals+=("$(extract_field "$bprof" rebuild)")
      buw_vals+=("$(extract_field "$bprof" usm_write)")
      brbc_vals+=("$(extract_field "$bprof" readback)")
      bcp_vals+=("$(extract_field "$bprof" copy)")
      bused=$((bused + 1))
    done

    if [ "$bused" -ge 2 ]; then
      bk_med="$(printf '%s\n' "${bk_vals[@]}" | sort -n | awk '{a[NR]=$1} END{print a[int(NR/2)+1]}')"
      bs_med="$(printf '%s\n' "${bs_vals[@]}" | sort -n | awk '{a[NR]=$1} END{print a[int(NR/2)+1]}')"

      kdelta="$(awk -v a="$k_med" -v b="$bk_med" 'BEGIN{printf "%+.2f", a-b}')"
      sdelta="$(awk -v a="$s_med" -v b="$bs_med" 'BEGIN{printf "%+.2f", a-b}')"

      echo "  vs BASELINE: kernel=${kdelta}ms submit=${sdelta}ms (usable rounds=$usable)"
    fi
  fi
done
} > "$OUTFILE"

echo "Table written to $OUTFILE"
wc -l "$OUTFILE"