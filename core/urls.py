from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('upload/', views.upload_document, name='upload_document'),
    path('chat/<int:session_id>/', views.chat_session, name='chat_session'),
    path('api/ask/', views.api_ask, name='api_ask'),
]
