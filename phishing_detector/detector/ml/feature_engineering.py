import re
import math
from urllib.parse import urlparse
from collections import Counter

PHISHING_KEYWORDS = [
    'login', 'signin', 'verify', 'verification', 'secure', 'security',
    'account', 'update', 'confirm', 'password', 'bank', 'paypal', 'amazon',
    'apple', 'microsoft', 'google', 'facebook', 'netflix', 'billing',
    'payment', 'checkout', 'credential', 'auth', 'support', 'admin',
    'reset', 'recover', 'unlock', 'suspended', 'urgent', 'alert',
]

LEGIT_TLDS = {'com', 'org', 'edu', 'gov', 'net', 'io', 'co', 'uk', 'ca', 'au'}


def calculate_entropy(text):
    if not text:
        return 0.0
    counts = Counter(text)
    probs = [c / len(text) for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs if p > 0)


def extract_features(url):
    try:
        parsed = urlparse(url)
    except Exception:
        parsed = None

    domain = parsed.netloc if parsed else ''
    path = parsed.path if parsed else ''
    scheme = parsed.scheme if parsed else ''

    domain_clean = domain.split(':')[0] if domain else ''
    domain_parts = domain_clean.split('.') if domain_clean else []
    subdomain_parts = domain_parts[:-2] if len(domain_parts) > 2 else []
    tld = domain_parts[-1] if domain_parts else ''

    url_lower = url.lower()

    return [
        len(url),
        len(domain_clean),
        len(path),
        url.count('.'),
        url.count('-'),
        url.count('_'),
        url.count('@'),
        url.count('?'),
        url.count('='),
        url.count('%'),
        url.count('//'),
        int(bool(re.match(r'^https?://\d+\.\d+\.\d+\.\d+', url))),
        len(subdomain_parts),
        path.count('/'),
        int(scheme == 'https'),
        int(tld in LEGIT_TLDS),
        sum(1 for kw in PHISHING_KEYWORDS if kw in url_lower),
        sum(c.isdigit() for c in domain_clean),
        calculate_entropy(domain_clean),
        int(any(c in url for c in ['!', '#', '$', '&', '*', '^'])),
    ]


def extract_features_batch(urls):
    return [extract_features(url) for url in urls]