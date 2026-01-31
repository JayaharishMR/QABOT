# src/crawler.py
import time
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse
from typing import List, Set

import requests
from bs4 import BeautifulSoup


@dataclass
class Page:
    url: str
    title: str
    content: str


class Crawler:
    def __init__(self, base_url: str, max_pages: int = 30, delay: float = 1.0):
        self.base_url = base_url
        self.max_pages = max_pages
        self.delay = delay
        self.visited: Set[str] = set()
        self.base_domain = urlparse(base_url).netloc

    def extract_links(self, html: str, current_url: str) -> List[str]:
        """Extract internal links from HTML."""
        soup = BeautifulSoup(html, 'html.parser')
        links = []

        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']

            # Skip anchors and empty links
            if not href or href.startswith('#'):
                continue

            # Convert relative URLs to absolute
            absolute_url = urljoin(current_url, href)
            parsed = urlparse(absolute_url)

            # Only keep internal links (same domain)
            if parsed.netloc == self.base_domain:
                # Normalize URL (remove fragment)
                clean_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                if clean_url.endswith('/') or '.' not in parsed.path.split('/')[-1]:
                    if not clean_url.endswith('/'):
                        clean_url += '/'
                links.append(clean_url)

        return list(set(links))

    def extract_content(self, html: str, url: str) -> Page:
        """Extract main content from HTML, skipping nav/footer."""
        soup = BeautifulSoup(html, 'html.parser')

        # Get title
        title_tag = soup.find('title')
        title = title_tag.get_text(strip=True) if title_tag else url

        # Remove unwanted elements
        for element in soup.find_all(['nav', 'footer', 'header', 'script', 'style', 'aside']):
            element.decompose()

        # Try to find main content area
        main_content = soup.find('main') or soup.find('article') or soup.find('body')

        if main_content:
            # Get text, preserving some structure
            text = main_content.get_text(separator='\n', strip=True)
        else:
            text = soup.get_text(separator='\n', strip=True)

        # Clean up whitespace
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        content = '\n'.join(lines)

        return Page(url=url, title=title, content=content)

    def fetch_page(self, url: str) -> str | None:
        """Fetch a single page with error handling."""
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            return response.text
        except requests.RequestException as e:
            print(f"Error fetching {url}: {e}")
            return None

    def crawl(self) -> List[Page]:
        """Crawl the website starting from base_url."""
        pages: List[Page] = []
        queue: List[str] = [self.base_url]

        while queue and len(pages) < self.max_pages:
            url = queue.pop(0)

            if url in self.visited:
                continue

            self.visited.add(url)
            print(f"Crawling ({len(pages) + 1}/{self.max_pages}): {url}")

            html = self.fetch_page(url)
            if html is None:
                continue

            # Extract content
            page = self.extract_content(html, url)
            if page.content:  # Only add pages with content
                pages.append(page)

            # Extract and queue new links
            links = self.extract_links(html, url)
            for link in links:
                if link not in self.visited and link not in queue:
                    queue.append(link)

            # Be polite
            time.sleep(self.delay)

        print(f"Crawled {len(pages)} pages")
        return pages
