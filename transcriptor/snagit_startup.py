import os
from pathlib import Path
import subprocess
import sys
import time


TASK_NAME = 'Video Transcriptor - Snagit'
ROOT = Path(__file__).resolve().parents[1]


def setup_startup(folder, language, *, remove=False):
    if sys.platform != 'win32':
        raise RuntimeError('Snagit startup automation is available only on Windows')
    environment = os.environ.copy()
    environment['SNAGIT_TASK_NAME'] = TASK_NAME
    if remove:
        script = '''
        $task = Get-ScheduledTask -TaskName $env:SNAGIT_TASK_NAME -ErrorAction SilentlyContinue
        if ($task) {
            Stop-ScheduledTask -InputObject $task
            Unregister-ScheduledTask -InputObject $task -Confirm:$false
        }
        '''
    else:
        if not folder.is_dir():
            raise RuntimeError(f'Snagit folder not found: {folder}')
        pythonw = Path(sys.executable).with_name('pythonw.exe')
        if not pythonw.is_file():
            raise RuntimeError(f'Windowless Python not found: {pythonw}')
        log = Path(environment['LOCALAPPDATA']) / 'VideoTranscriptor' / 'snagit-tray.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        environment['SNAGIT_PYTHONW'] = str(pythonw)
        environment['SNAGIT_TASK_COMMAND'] = subprocess.list2cmdline([
            '-m', 'transcriptor.snagit_tray', '--watch', '--folder', str(folder.resolve()),
            '--language', language, '--since-ns', str(time.time_ns()),
        ])
        environment['SNAGIT_TASK_ROOT'] = str(ROOT)
        script = r'''
        $task = Get-ScheduledTask -TaskName $env:SNAGIT_TASK_NAME -ErrorAction SilentlyContinue
        $arguments = $env:SNAGIT_TASK_COMMAND
        if ($task) {
            $previous = $task.Actions[0].Arguments
            if ($previous -match '-EncodedCommand\s+(\S+)') {
                $previous = [Text.Encoding]::Unicode.GetString([Convert]::FromBase64String($Matches[1]))
            }
            if ($previous -match '--since-ns\s+(\d+)') {
                $arguments = $arguments -replace '\d+$', $Matches[1]
            }
        }
        $action = New-ScheduledTaskAction -Execute $env:SNAGIT_PYTHONW `
            -Argument $arguments -WorkingDirectory $env:SNAGIT_TASK_ROOT
        if (-not $task) {
            $user = [Security.Principal.WindowsIdentity]::GetCurrent().Name
            $trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
            $principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
            $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
                -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew `
                -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
            Register-ScheduledTask -TaskName $env:SNAGIT_TASK_NAME -Action $action -Trigger $trigger `
                -Principal $principal -Settings $settings | Out-Null
        } else {
            Set-ScheduledTask -TaskName $env:SNAGIT_TASK_NAME -Action $action | Out-Null
        }
        if (-not $task -or $task.State -ne 'Running') {
            Start-ScheduledTask -TaskName $env:SNAGIT_TASK_NAME
        }
        '''
    subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
                    "$ErrorActionPreference = 'Stop'; " + script], env=environment, check=True)
    if remove:
        print(f'Removed startup task: {TASK_NAME}')
    else:
        print(f'Startup task enabled: {TASK_NAME}\nLog: {log}')