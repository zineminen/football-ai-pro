"""Process-local gate for memory-intensive training and full-league crawling."""

import threading

# The free Render API instance has a 512 MiB memory ceiling. Training and
# full-league HTML/JSON collection must not allocate their working sets together.
HEAVY_OPERATION_LOCK = threading.Lock()
