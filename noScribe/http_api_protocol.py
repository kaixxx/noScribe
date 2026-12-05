"""Version of the HTTP contract shared by the desktop client and server.

This is deliberately independent of the backend plugin protocol.  Either
contract may evolve without forcing an unrelated version bump in the other.
"""

# Version 3 moves the native endpoints to /noscribe and requires queued jobs
# for all inference. It retains the retry: true segment reset from version 2.
NOSCRIBE_HTTP_API_PROTOCOL_VERSION = 3
OPUS_UPLOAD_FEATURE = "opus_upload"
AUDIO_UPLOAD_CONTENT_TYPES = {".flac": "audio/flac", ".opus": "audio/ogg"}
