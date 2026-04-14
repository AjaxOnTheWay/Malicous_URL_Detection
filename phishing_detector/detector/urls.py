from django.urls import path
from detector import views

urlpatterns = [
    path('', views.index, name='index'),
    path('check/', views.check_url, name='check_url'),
    path('history/', views.history, name='history'),
    path('api/check/', views.api_check, name='api_check'),
]