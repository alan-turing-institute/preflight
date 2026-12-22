# Rendered by slurm/install/components/portal.py. Open OnDemand runs it at every request as: awk -f THIS MAP IDENTITY
# and takes what it prints as the Linux user; nothing printed: nobody. A line of the map is `"IDENTITY" user`.
# Apache URL-encodes the identity first (user_map.lua, r:escape); `@` is the only character of ours that this changes.
BEGIN { wanted = "\"" ARGV[2] "\""; gsub(/%40/, "@", wanted); ARGC = 2 }  # ARGC: the identity is not a file to read
$1 == wanted { print $2; exit }
