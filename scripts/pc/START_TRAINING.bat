@echo off
title EECE 693 training queue - keep this window open
powershell -NoExit -ExecutionPolicy Bypass -File "%~dp0start_queue.ps1" pc
