# Tessel Cloud API Rate Limits

The Free tier allows 100 requests per minute per API key. The Pro tier allows 1,000 requests per minute, and the Enterprise tier allows 10,000 requests per minute. Requests above the limit receive an HTTP 429 response with a Retry-After header. Webhooks are retried 5 times with exponential backoff before being marked as failed.
