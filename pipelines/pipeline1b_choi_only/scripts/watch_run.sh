#!/bin/bash
# Bộ giám sát chung cho mọi lượt chạy dài có gọi LLM: tự kill & chạy lại khi TREO hoặc lỗi.
#
#   scripts/watch_run.sh NAME STALL TRIES -- lệnh ...
#
#   NAME   tên lượt: log ở outputs/exp_mas_trace_macdys/_runs/NAME.run.log, sự kiện ở NAME.events.log
#   STALL  số giây log không tăng thì coi là treo (nên > LLM_TIMEOUT; bật LLM_HEARTBEAT=1 để mỗi request in một dòng)
#   TRIES  số lần chạy tối đa
#
# Chạy lại an toàn vì cache LLM (outputs/llm_cache) giữ mọi lượt gọi đã xong: lần sau chỉ gọi phần còn thiếu.
# Thành công = lệnh thoát mã 0. Theo dõi: tail -f outputs/exp_mas_trace_macdys/_runs/NAME.events.log
cd /home/hvu6582/khoa_luan_tot_nghiep/macadhd
RUN=outputs/exp_mas_trace_macdys/_runs
name=$1 STALL=$2 tries=$3; shift 3; [ "$1" = "--" ] && shift
LOG=$RUN/$name.events.log; PLOG=$RUN/$name.run.log
say(){ echo "$(date '+%d/%m %H:%M:%S') [$name] $*" | tee -a "$LOG"; }
export LLM_HEARTBEAT=${LLM_HEARTBEAT:-1} PYTHONUNBUFFERED=1
for try in $(seq 1 "$tries"); do
  say "lần $try bắt đầu: $*"
  setsid "$@" >> "$PLOG" 2>&1 &
  pid=$!; last=$(stat -c %s "$PLOG"); last_t=$(date +%s)
  while kill -0 $pid 2>/dev/null; do
    sleep 30
    now=$(stat -c %s "$PLOG")
    if [ "$now" != "$last" ]; then last=$now; last_t=$(date +%s)
    elif [ $(( $(date +%s) - last_t )) -gt "$STALL" ]; then
      say "TREO: log đứng ${STALL}s -> kill cả nhóm tiến trình, chạy lại"
      kill -TERM -$pid 2>/dev/null; sleep 5; kill -KILL -$pid 2>/dev/null; break
    fi
  done
  wait $pid 2>/dev/null; rc=$?
  if [ $rc -eq 0 ]; then say "XONG (lần $try)"; exit 0; fi
  why=$(grep -E 'Traceback|Error|thất bại|tokens per day|403|401' "$PLOG" | tail -1 | cut -c1-160)
  say "dừng mã $rc: ${why:-không rõ} -> chờ 30s"; sleep 30
done
say "THẤT BẠI sau $tries lần"; exit 1
