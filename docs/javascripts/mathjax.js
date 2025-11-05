// MathJax configuration for mathematical notation
window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
    packages: ['base', 'ams', 'noerrors', 'noundefined']
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex"
  }
};

// Custom JavaScript for enhanced documentation features
document$.subscribe(() => {
  
  // Add copy buttons to code blocks
  const codeBlocks = document.querySelectorAll('pre code');
  codeBlocks.forEach((block, index) => {
    const button = document.createElement('button');
    button.className = 'md-clipboard md-icon';
    button.title = 'Copy to clipboard';
    button.innerHTML = '📋';
    button.style.cssText = `
      position: absolute;
      top: 0.5rem;
      right: 0.5rem;
      padding: 0.25rem;
      background: rgba(0,0,0,0.1);
      border: none;
      border-radius: 4px;
      cursor: pointer;
      font-size: 0.8rem;
    `;
    
    button.addEventListener('click', () => {
      navigator.clipboard.writeText(block.textContent).then(() => {
        button.innerHTML = '✅';
        setTimeout(() => {
          button.innerHTML = '📋';
        }, 2000);
      });
    });
    
    const pre = block.parentElement;
    pre.style.position = 'relative';
    pre.appendChild(button);
  });
  
  // Add smooth scrolling for anchor links
  const anchors = document.querySelectorAll('a[href^="#"]');
  anchors.forEach(anchor => {
    anchor.addEventListener('click', function (e) {
      e.preventDefault();
      const target = document.querySelector(this.getAttribute('href'));
      if (target) {
        target.scrollIntoView({
          behavior: 'smooth',
          block: 'start'
        });
      }
    });
  });
  
  // Add loading animation for external links
  const externalLinks = document.querySelectorAll('a[href^="http"]');
  externalLinks.forEach(link => {
    if (!link.hostname.includes(window.location.hostname)) {
      link.setAttribute('target', '_blank');
      link.setAttribute('rel', 'noopener noreferrer');
      link.innerHTML += ' 🔗';
    }
  });
  
  // Auto-hide navigation on scroll (mobile)
  if (window.innerWidth <= 768) {
    let lastScrollTop = 0;
    const header = document.querySelector('.md-header');
    
    window.addEventListener('scroll', () => {
      const scrollTop = window.pageYOffset || document.documentElement.scrollTop;
      
      if (scrollTop > lastScrollTop && scrollTop > 100) {
        // Scrolling down
        header.style.transform = 'translateY(-100%)';
      } else {
        // Scrolling up
        header.style.transform = 'translateY(0)';
      }
      
      lastScrollTop = scrollTop;
    });
  }
  
  // Add progress bar for long pages
  const addProgressBar = () => {
    const progressBar = document.createElement('div');
    progressBar.id = 'reading-progress';
    progressBar.style.cssText = `
      position: fixed;
      top: 0;
      left: 0;
      width: 0%;
      height: 3px;
      background: linear-gradient(90deg, #667eea, #764ba2);
      z-index: 9999;
      transition: width 0.1s ease;
    `;
    document.body.appendChild(progressBar);
    
    window.addEventListener('scroll', () => {
      const winScroll = document.body.scrollTop || document.documentElement.scrollTop;
      const height = document.documentElement.scrollHeight - document.documentElement.clientHeight;
      const scrolled = (winScroll / height) * 100;
      progressBar.style.width = scrolled + '%';
    });
  };
  
  // Only add progress bar for content pages
  if (document.querySelector('.md-content__inner')) {
    addProgressBar();
  }
  
  // Add table of contents highlighting
  const tocLinks = document.querySelectorAll('.md-nav--secondary .md-nav__link');
  const headings = document.querySelectorAll('h1, h2, h3, h4, h5, h6');
  
  if (tocLinks.length > 0 && headings.length > 0) {
    const observer = new IntersectionObserver((entries) => {
      entries.forEach(entry => {
        const id = entry.target.getAttribute('id');
        const tocLink = document.querySelector(`.md-nav--secondary a[href="#${id}"]`);
        
        if (entry.isIntersecting) {
          // Remove active class from all links
          tocLinks.forEach(link => link.classList.remove('md-nav__link--active'));
          // Add active class to current link
          if (tocLink) {
            tocLink.classList.add('md-nav__link--active');
          }
        }
      });
    }, {
      rootMargin: '-20% 0% -80% 0%'
    });
    
    headings.forEach(heading => {
      if (heading.id) {
        observer.observe(heading);
      }
    });
  }
  
  // Add keyboard shortcuts
  document.addEventListener('keydown', (e) => {
    // Press '/' to focus search
    if (e.key === '/' && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      const searchInput = document.querySelector('.md-search__input');
      if (searchInput) {
        searchInput.focus();
      }
    }
    
    // Press 'Escape' to close search
    if (e.key === 'Escape') {
      const searchInput = document.querySelector('.md-search__input');
      if (searchInput && document.activeElement === searchInput) {
        searchInput.blur();
      }
    }
  });
  
  // Add code syntax highlighting enhancements
  const codeElements = document.querySelectorAll('code[class*="language-"]');
  codeElements.forEach(code => {
    const language = code.className.match(/language-(\w+)/);
    if (language) {
      const lang = language[1];
      const badge = document.createElement('span');
      badge.textContent = lang.toUpperCase();
      badge.className = 'code-language-badge';
      badge.style.cssText = `
        position: absolute;
        top: 0.25rem;
        left: 0.5rem;
        background: var(--md-primary-fg-color);
        color: white;
        padding: 0.125rem 0.5rem;
        font-size: 0.75rem;
        border-radius: 0 0 4px 4px;
        font-weight: 500;
      `;
      
      const pre = code.parentElement;
      pre.style.position = 'relative';
      pre.insertBefore(badge, code);
    }
  });
  
  // Add search result highlighting
  const highlightSearchTerms = () => {
    const urlParams = new URLSearchParams(window.location.search);
    const searchTerm = urlParams.get('h');
    
    if (searchTerm) {
      const walker = document.createTreeWalker(
        document.querySelector('.md-content'),
        NodeFilter.SHOW_TEXT,
        null,
        false
      );
      
      const textNodes = [];
      let node;
      
      while (node = walker.nextNode()) {
        textNodes.push(node);
      }
      
      textNodes.forEach(textNode => {
        const parent = textNode.parentNode;
        if (parent.tagName !== 'SCRIPT' && parent.tagName !== 'STYLE') {
          const regex = new RegExp(`(${searchTerm})`, 'gi');
          const text = textNode.textContent;
          
          if (regex.test(text)) {
            const highlighted = text.replace(regex, '<mark>$1</mark>');
            const wrapper = document.createElement('span');
            wrapper.innerHTML = highlighted;
            parent.replaceChild(wrapper, textNode);
          }
        }
      });
    }
  };
  
  // Apply search highlighting after page load
  setTimeout(highlightSearchTerms, 100);
});

// Theme toggle enhancement
const toggleTheme = () => {
  const currentTheme = document.body.getAttribute('data-md-color-scheme');
  const newTheme = currentTheme === 'default' ? 'slate' : 'default';
  
  document.body.setAttribute('data-md-color-scheme', newTheme);
  localStorage.setItem('theme', newTheme);
};

// Restore saved theme
const savedTheme = localStorage.getItem('theme');
if (savedTheme) {
  document.body.setAttribute('data-md-color-scheme', savedTheme);
}

// Add theme toggle button (if not already present)
document.addEventListener('DOMContentLoaded', () => {
  const header = document.querySelector('.md-header__inner');
  if (header && !document.querySelector('.theme-toggle')) {
    const themeToggle = document.createElement('button');
    themeToggle.className = 'theme-toggle md-header__button md-icon';
    themeToggle.title = 'Toggle theme';
    themeToggle.innerHTML = '🌓';
    themeToggle.addEventListener('click', toggleTheme);
    
    header.appendChild(themeToggle);
  }
});
