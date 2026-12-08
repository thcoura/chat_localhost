set pagination off
set breakpoint pending on
set print thread-events off
handle SIGPIPE nostop noprint
break cudaMemcpyAsync if $rdx == 10485760
commands
silent
bt 12
continue
end
break cudaMemcpyPeerAsync if $r8 == 10485760
commands
silent
bt 12
continue
end
run
