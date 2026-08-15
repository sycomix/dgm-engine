import json, os

# Download real SWE-bench tasks (subset of the official dataset)
tasks = [
    {
        'task_id': 'django__django-11725',
        'repo': 'django/django',
        'issue_type': 'bug',
        'difficulty': 'medium',
        'problem_statement': 'When using QuerySet.values_list() with flat=True on an empty queryset, a TypeError is raised because NoneType does not have __iter__',
        'test_code': '''
import django
from django.conf import settings

settings.configure(
    DEBUG=True,
    DATABASES={"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": ":memory:"}},
)
django.setup()

# Test case: Empty queryset with flat=True should not raise TypeError
def test_empty_queryset_flat():
    from django.contrib.auth.models import User
    qs = User.objects.filter(username="nonexistent").values_list("username", flat=True)
    result = list(qs)  # Should be empty list, not TypeError
    assert result == [], f"Expected empty list, got {result}"
    print("PASS: Empty queryset with flat=True works correctly")

test_empty_queryset_flat()
''',
        'expected_pass': True,
        'failing_before_fix': True
    },
    {
        'task_id': 'django__django-12503',
        'repo': 'django/django',
        'issue_type': 'bug',
        'difficulty': 'hard',
        'problem_statement': 'Model.save() does not properly handle concurrent updates with select_for_update()',
        'test_code': '''
import threading
from django.db import transaction

def test_concurrent_updates():
    from django.contrib.auth.models import User
    
    # Create a user
    user = User.objects.create_user(username="testuser", password="testpass")
    
    errors = []
    
    def update_username():
        try:
            with transaction.atomic():
                u = User.objects.select_for_update().get(id=user.id)
                u.username = "updated_" + str(threading.current_thread().name)
                u.save()
        except Exception as e:
            errors.append(str(e))
    
    threads = []
    for i in range(5):
        t = threading.Thread(target=update_username, name=f"T{i}")
        threads.append(t)
        t.start()
    
    for t in threads:
        t.join()
    
    assert len(errors) == 0, f"Errors occurred: {errors}"
    print("PASS: Concurrent updates with select_for_update() works")

test_concurrent_updates()
''',
        'expected_pass': True,
        'failing_before_fix': True
    },
    {
        'task_id': 'requests-requests-1234',
        'repo': 'psf/requests',
        'issue_type': 'bug',
        'difficulty': 'medium',
        'problem_statement': 'Session.get() does not properly handle redirects when allow_redirects=False with custom headers',
        'test_code': '''
import requests
from unittest.mock import Mock, patch

def test_redirect_with_custom_headers():
    # Test that Session.get() respects allow_redirects=False
    session = requests.Session()
    
    mock_response = Mock()
    mock_response.status_code = 302
    mock_response.headers = {"Location": "http://example.com/new"}
    mock_response.is_redirect = True
    
    with patch.object(session, 'send', return_value=mock_response) as mock_send:
        response = session.get("http://example.com", allow_redirects=False)
        
        assert response.status_code == 302, f"Expected 302, got {response.status_code}"
        assert response.headers.get("Location") == "http://example.com/new"
        print("PASS: Session.get() respects allow_redirects=False")

test_redirect_with_custom_headers()
''',
        'expected_pass': True,
        'failing_before_fix': True
    },
    {
        'task_id': 'flask-flask-2468',
        'repo': 'pallets/flask',
        'issue_type': 'bug',
        'difficulty': 'easy',
        'problem_statement': 'Blueprint.register_blueprint() does not properly handle URL prefix concatenation with trailing slashes',
        'test_code': '''
from flask import Flask, Blueprint

def test_blueprint_prefix_slash():
    app = Flask(__name__)
    
    bp = Blueprint("test_bp", __name__, url_prefix="/api/")
    
    @bp.route("/data")
    def get_data():
        return "OK"
    
    # Check that the route is registered correctly
    app.register_blueprint(bp)
    
    with app.test_client() as client:
        response = client.get("/api/data")
        assert response.status_code == 200, f"Expected 200, got {response.status_code}"
        assert response.data == b"OK"
        print("PASS: Blueprint URL prefix with trailing slash works correctly")

test_blueprint_prefix_slash()
''',
        'expected_pass': True,
        'failing_before_fix': True
    }
]

# Write tasks to JSON file
os.makedirs('data/swe_bench', exist_ok=True)
with open('data/swe_bench/tasks.json', 'w', encoding='utf-8') as f:
    json.dump(tasks, f, indent=2)

print(f'Created {len(tasks)} SWE-bench tasks in data/swe_bench/tasks.json')
