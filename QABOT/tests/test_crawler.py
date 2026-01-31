# tests/test_crawler.py
import pytest
from unittest.mock import patch, Mock
from src.crawler import Crawler, Page


class TestCrawler:
    def test_extract_links_from_html(self):
        """Test that links are correctly extracted from HTML."""
        crawler = Crawler(base_url="https://fastapi.tiangolo.com", max_pages=30)
        html = '''
        <html>
        <body>
            <a href="/tutorial/">Tutorial</a>
            <a href="/advanced/">Advanced</a>
            <a href="https://github.com/tiangolo">External</a>
            <a href="#section">Anchor</a>
        </body>
        </html>
        '''
        links = crawler.extract_links(html, "https://fastapi.tiangolo.com/")

        assert "https://fastapi.tiangolo.com/tutorial/" in links
        assert "https://fastapi.tiangolo.com/advanced/" in links
        assert "https://github.com/tiangolo" not in links  # external
        assert "#section" not in links  # anchor

    def test_extract_content_from_html(self):
        """Test that main content is extracted, skipping nav/footer."""
        crawler = Crawler(base_url="https://fastapi.tiangolo.com", max_pages=30)
        html = '''
        <html>
        <head><title>FastAPI Tutorial</title></head>
        <body>
            <nav>Navigation content</nav>
            <main>
                <article>
                    <h1>Main Title</h1>
                    <p>This is the main content.</p>
                </article>
            </main>
            <footer>Footer content</footer>
        </body>
        </html>
        '''
        page = crawler.extract_content(html, "https://fastapi.tiangolo.com/tutorial/")

        assert page.title == "FastAPI Tutorial"
        assert "Main Title" in page.content
        assert "main content" in page.content
        assert "Navigation content" not in page.content
        assert "Footer content" not in page.content

    @patch('src.crawler.requests.get')
    def test_crawl_respects_max_pages(self, mock_get):
        """Test that crawler stops at max_pages limit."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = '''
        <html>
        <head><title>Page</title></head>
        <body><main><p>Content</p></main></body>
        </html>
        '''
        mock_get.return_value = mock_response

        crawler = Crawler(base_url="https://fastapi.tiangolo.com", max_pages=3)
        pages = crawler.crawl()

        assert len(pages) <= 3
