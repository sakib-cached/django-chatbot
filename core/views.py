import json
from django.shortcuts import render, redirect
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from .models import Document, ChatSession, ChatMessage
from .services.ingestion import process_document
from .services.qa import QAService

def home(request):
    documents = Document.objects.all()
    sessions = ChatSession.objects.all().order_by('-created_at')
    return render(request, 'home.html', {'documents': documents, 'sessions': sessions})

def upload_document(request):
    if request.method == 'POST' and request.FILES.get('file'):
        title = request.POST.get('title', 'Untitled')
        doc = Document.objects.create(title=title, file=request.FILES['file'])
        process_document(doc)
        return redirect('home')
    return render(request, 'upload.html')

def chat_session(request, session_id):
    session = ChatSession.objects.get(id=session_id)
    return render(request, 'chat.html', {'session': session})

@csrf_exempt
def api_ask(request):
    if request.method == 'POST':
        data = json.loads(request.body)
        question = data.get('question', '')
        session_id = data.get('session_id')

        session = None
        if session_id:
            session = ChatSession.objects.get(id=session_id)
        else:
            session = ChatSession.objects.create()

            return JsonResponse({
                "answer": '',
                "source_pages": '',
                "score": '',
                "session_id": session.id
            })

        ChatMessage.objects.create(session=session, role='user', content=question)

        qa_service = QAService.get_instance()
        result = qa_service.ask(question)

        if result['answer'] == '<s>':
            answer = 'Sorry I have no knowledge about it'
            ChatMessage.objects.create(session=session, role='assistant', content=answer)
            return JsonResponse({
                "answer": answer,
                "source_pages": '',
                "score": '',
                "session_id": session.id
            })

        ChatMessage.objects.create(session=session, role='assistant', content=result['answer'])
        
        return JsonResponse({
            "answer": result['answer'], 
            "source_pages": result['source_pages'],
            "score": result['score'],
            "session_id": session.id
        })
    return JsonResponse({"error": "Only POST allowed."})
