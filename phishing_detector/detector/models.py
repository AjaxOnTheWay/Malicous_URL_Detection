from django.db import models
from django.utils import timezone


class URLCheck(models.Model):
    url = models.TextField()
    verdict = models.CharField(max_length=10)   # 'SAFE' or 'MALICIOUS'
    risk_level = models.CharField(max_length=10) # 'Low', 'Medium', 'High'
    confidence = models.FloatField()
    safe_probability = models.FloatField(default=0.0)
    malicious_probability = models.FloatField(default=0.0)
    checked_at = models.DateTimeField(default=timezone.now)

    class Meta:
        ordering = ['-checked_at']

    def __str__(self):
        return f"[{self.verdict}] {self.url[:60]}"

    @property
    def is_malicious(self):
        return self.verdict == 'MALICIOUS'

    @property
    def short_url(self):
        return self.url if len(self.url) <= 60 else self.url[:57] + '...'