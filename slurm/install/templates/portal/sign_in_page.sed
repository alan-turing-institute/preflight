# Rendered by slurm/install/components/portal.py; applied to a copy of Open OnDemand's password.html at each Dex start.
# The page's "Select another login method" link becomes the GitHub button. Dex takes the link's address from the page's
# own `back` parameter, which anyone can write, so it is used only when it leads back into Dex. One edit, so that the
# address is never used without that condition, whatever a later version of the page looks like.
s|<a [^>]*href="javascript:history.back()">Select another login method</a>|{{ if eq (printf "%.${prefix_length}s" .BackLink) "${prefix}" }}<a tabindex="0" class="btn btn-light shadow-sm d-inline-flex align-items-center" href="{{ .BackLink }}\&amp;connector_id=${connector}"><span class="dex-btn-icon dex-btn-icon--${connector}"></span> Sign in with ${name}</a>{{ end }}|
