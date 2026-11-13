"""
Test suite for src.data.anilist_client

Tests are split into two groups:
  - LIVE tests (Tests 1-3): Make real API calls to validate end-to-end behavior.
    These are few, quick, and use caching to avoid redundant network hits.
  - MOCK tests (Tests 4-8): Use unittest.mock to simulate error conditions
    without touching the network. These validate retry/non-retry behavior.

Run from project root:
    python tests/test_anilist_client.py
"""

import logging
import os
import sys
import time
from unittest.mock import MagicMock, patch

# Ensure project root is on sys.path for the src import
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import requests
from src.data.anilist_client import (
    execute_query,
    fetch_anime_by_mal_id,
    fetch_anime_batch_by_mal_ids,
)

# Show INFO-level logs so we can observe rate-limit and retry messages
logging.basicConfig(
    level=logging.INFO,
    format="%(name)s — %(levelname)s — %(message)s",
)

passed = 0
failed = 0


def report(name, success, detail=""):
    global passed, failed
    if success:
        passed += 1
        print(f"  ✓ PASSED — {name}")
    else:
        failed += 1
        print(f"  ✗ FAILED — {name}: {detail}")


# =========================================================================
# LIVE API TESTS (cached after first run)
# =========================================================================


def test_live_single_lookup():
    """Test 1: Fetch Cowboy Bebop by MAL ID (live, then cached)."""
    print("\n" + "=" * 70)
    print("TEST 1: Live single lookup — MAL ID 1 → Cowboy Bebop")
    print("=" * 70)

    result = fetch_anime_by_mal_id(1)
    report(
        "Returns non-None result",
        result is not None,
    )
    report(
        "idMal == 1",
        result is not None and result.get("idMal") == 1,
    )
    report(
        "Title is Cowboy Bebop",
        result is not None and result.get("title", {}).get("romaji") == "Cowboy Bebop",
    )

    if result:
        print(f"  (AniList ID: {result['id']}, Score: {result.get('averageScore')}/100)")


def test_live_cache_hit():
    """Test 2: Second identical call returns from disk cache, no network delay."""
    print("\n" + "=" * 70)
    print("TEST 2: Cache hit — near-instant return")
    print("=" * 70)

    t0 = time.time()
    result = fetch_anime_by_mal_id(1)  # same as Test 1
    elapsed = time.time() - t0

    report(
        f"Returns in < 1.0 s (actual: {elapsed:.4f} s)",
        result is not None and elapsed < 1.0,
    )


def test_live_batch_lookup():
    """Test 3: Batch idMal_in lookup with 5 known MAL IDs."""
    print("\n" + "=" * 70)
    print("TEST 3: Live batch idMal_in lookup")
    print("=" * 70)

    test_ids = [1, 20, 1535, 5114, 21]
    results = fetch_anime_batch_by_mal_ids(test_ids)
    returned_ids = {r["idMal"] for r in results if r.get("idMal") is not None}

    report(
        f"Returned {len(results)} records (expected 5)",
        len(results) == 5,
    )

    for mid in test_ids:
        report(f"MAL ID {mid} present", mid in returned_ids)

    for r in results:
        score = r.get("averageScore") or "N/A"
        print(f"    • {r['title']['romaji'][:40]:40s} | MAL: {r['idMal']} | Score: {score}")


# =========================================================================
# MOCK TESTS — error handling without live API calls
# =========================================================================


def _make_mock_response(status_code, json_body=None, headers=None):
    """Create a mock requests.Response object."""
    mock_resp = MagicMock(spec=requests.Response)
    mock_resp.status_code = status_code
    mock_resp.reason = "Mocked"
    mock_resp.headers = headers or {}
    mock_resp.json.return_value = json_body or {}

    # Make raise_for_status behave correctly for 4xx/5xx
    if 400 <= status_code < 600:
        http_error = requests.exceptions.HTTPError(
            f"{status_code} Mocked Error",
            response=mock_resp,
        )
        mock_resp.raise_for_status.side_effect = http_error
    else:
        mock_resp.raise_for_status.return_value = None

    return mock_resp


def test_mock_graphql_errors_no_retry():
    """Test 4: GraphQL errors in JSON body → ValueError raised immediately, no retries."""
    print("\n" + "=" * 70)
    print("TEST 4: [MOCK] GraphQL errors in response → no retry")
    print("=" * 70)

    error_body = {
        "data": None,
        "errors": [{"message": "Cannot query field 'bogus' on type 'Query'."}],
    }
    mock_resp = _make_mock_response(200, json_body=error_body)

    with patch("src.data.anilist_client.requests.post", return_value=mock_resp) as mock_post:
        with patch("src.data.anilist_client.time.sleep"):  # skip delays
            try:
                execute_query("{ bogus }", use_cache=False)
                report("ValueError raised", False, "No exception raised")
            except ValueError as e:
                report("ValueError raised", True)
                report(
                    "Error message contains field name",
                    "bogus" in str(e),
                    str(e),
                )
                # Verify: exactly 1 API call (no retries for permanent errors)
                report(
                    f"No retries (call count = {mock_post.call_count})",
                    mock_post.call_count == 1,
                    f"Expected 1, got {mock_post.call_count}",
                )
            except Exception as e:
                report("ValueError raised", False, f"Got {type(e).__name__}: {e}")


def test_mock_http_400_no_retry():
    """Test 5: HTTP 400 Bad Request → HTTPError raised immediately, no retries."""
    print("\n" + "=" * 70)
    print("TEST 5: [MOCK] HTTP 400 Bad Request → no retry")
    print("=" * 70)

    mock_resp = _make_mock_response(400)

    with patch("src.data.anilist_client.requests.post", return_value=mock_resp) as mock_post:
        with patch("src.data.anilist_client.time.sleep"):
            try:
                execute_query("invalid syntax!!", use_cache=False)
                report("HTTPError raised", False, "No exception raised")
            except requests.exceptions.HTTPError:
                report("HTTPError raised", True)
                report(
                    f"No retries (call count = {mock_post.call_count})",
                    mock_post.call_count == 1,
                    f"Expected 1, got {mock_post.call_count}",
                )
            except Exception as e:
                report("HTTPError raised", False, f"Got {type(e).__name__}: {e}")


def test_mock_http_429_retries():
    """Test 6: HTTP 429 → retries using Retry-After header, then succeeds."""
    print("\n" + "=" * 70)
    print("TEST 6: [MOCK] HTTP 429 rate limit → retries then succeeds")
    print("=" * 70)

    # First call: 429, second call: 200 with valid data
    resp_429 = _make_mock_response(429, headers={"Retry-After": "5"})
    # 429 should NOT trigger raise_for_status (it's handled before that line)
    resp_429.raise_for_status.side_effect = None

    resp_200 = _make_mock_response(200, json_body={"data": {"Media": {"id": 1}}})

    with patch("src.data.anilist_client.requests.post", side_effect=[resp_429, resp_200]) as mock_post:
        with patch("src.data.anilist_client.time.sleep") as mock_sleep:
            data = execute_query("query { Media(id:1) { id } }", use_cache=False)

            report("Returns valid data after retry", data.get("Media", {}).get("id") == 1)
            report(
                f"Made 2 API calls (call count = {mock_post.call_count})",
                mock_post.call_count == 2,
                f"Expected 2, got {mock_post.call_count}",
            )
            # Verify the Retry-After sleep was called with 5 seconds
            sleep_values = [call.args[0] for call in mock_sleep.call_args_list]
            report(
                "Respected Retry-After=5",
                5 in sleep_values,
                f"Sleep calls: {sleep_values}",
            )


def test_mock_http_500_retries_then_fails():
    """Test 7: HTTP 500 → retries with backoff, then raises after exhaustion."""
    print("\n" + "=" * 70)
    print("TEST 7: [MOCK] HTTP 500 server error → retries then fails")
    print("=" * 70)

    mock_resp = _make_mock_response(500)
    # 500 is handled before raise_for_status, so we need raise_for_status to NOT fire
    mock_resp.raise_for_status.side_effect = None

    with patch("src.data.anilist_client.requests.post", return_value=mock_resp) as mock_post:
        with patch("src.data.anilist_client.time.sleep"):
            try:
                execute_query("query { Media(id:1) { id } }", use_cache=False, max_retries=3)
                report("Exception raised", False, "No exception raised")
            except requests.exceptions.ConnectionError:
                report("ConnectionError raised after retries", True)
                report(
                    f"Retried {mock_post.call_count} times (expected 3)",
                    mock_post.call_count == 3,
                    f"Got {mock_post.call_count}",
                )
            except Exception as e:
                report("ConnectionError raised after retries", False, f"Got {type(e).__name__}: {e}")


def test_mock_network_timeout_retries():
    """Test 8: Network timeout → retries with backoff, then raises."""
    print("\n" + "=" * 70)
    print("TEST 8: [MOCK] Network timeout → retries then fails")
    print("=" * 70)

    timeout_error = requests.exceptions.Timeout("Connection timed out")

    with patch("src.data.anilist_client.requests.post", side_effect=timeout_error) as mock_post:
        with patch("src.data.anilist_client.time.sleep"):
            try:
                execute_query("query { Media(id:1) { id } }", use_cache=False, max_retries=3)
                report("Exception raised", False, "No exception raised")
            except requests.exceptions.Timeout:
                report("Timeout raised after retries", True)
                report(
                    f"Retried {mock_post.call_count} times (expected 3)",
                    mock_post.call_count == 3,
                    f"Got {mock_post.call_count}",
                )
            except Exception as e:
                report("Timeout raised after retries", False, f"Got {type(e).__name__}: {e}")


# =========================================================================
# Runner
# =========================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("AniList Client Test Suite — Phase 6.2.1 (Error Handling Review)")
    print("=" * 70)

    # Live tests (use cache after first run)
    test_live_single_lookup()
    test_live_cache_hit()
    test_live_batch_lookup()

    # Mocked error-handling tests (no network)
    test_mock_graphql_errors_no_retry()
    test_mock_http_400_no_retry()
    test_mock_http_429_retries()
    test_mock_http_500_retries_then_fails()
    test_mock_network_timeout_retries()

    print("\n" + "=" * 70)
    print(f"RESULTS: {passed} passed, {failed} failed")
    if failed == 0:
        print("ALL TESTS PASSED")
    print("=" * 70)

    sys.exit(1 if failed > 0 else 0)
