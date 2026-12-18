"""Sample the current board during one training run with read-only NVML calls."""
from pathlib import Path
import csv,sys,time,datetime,statistics
import pynvml as nv

def record(name,interval=20):
    nv.nvmlInit()
    board=nv.nvmlDeviceGetHandleByIndex(0)
    log=Path('analysis')/(name+'.log')
    dest=Path('analysis')/(name+'_gpu.csv')
    done=Path('runs')/name/'done.json'
    n=0
    print(nv.nvmlDeviceGetName(board))
    available=[]
    with dest.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['local_time','total_MiB','free_MiB','board_used_incl_reserved_MiB','temperature_C','gpu_util_pct','board_power_W'])
        while not Path('runs/PAUSE').exists() and not done.exists() and log.exists() and time.time()-log.stat().st_mtime<1800 and n<5000:
            m=nv.nvmlDeviceGetMemoryInfo(board)
            temp=nv.nvmlDeviceGetTemperature(board,nv.NVML_TEMPERATURE_GPU)
            util=nv.nvmlDeviceGetUtilizationRates(board).gpu
            power=nv.nvmlDeviceGetPowerUsage(board)/1000.
            vals=[datetime.datetime.now().isoformat(timespec='seconds'),m.total//2**20,m.free//2**20,m.used//2**20,temp,util,power]
            w.writerow(vals)
            f.flush()
            available.append(vals[2])
            if n%30==0:print(*vals)
            n+=1
            if done.exists(): break
            time.sleep(interval)
    nv.nvmlShutdown()
    if available:print('samples:',n,'min free MiB:',min(available),'median free MiB:',statistics.median(available))
if __name__=='__main__':record(sys.argv[1])
