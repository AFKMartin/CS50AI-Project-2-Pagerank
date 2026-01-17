import os
import random
import re
import sys

DAMPING = 0.85
SAMPLES = 10000


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python pagerank.py corpus")
    corpus = crawl(sys.argv[1])
    ranks = sample_pagerank(corpus, DAMPING, SAMPLES)
    print(f"PageRank Results from Sampling (n = {SAMPLES})")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")
    ranks = iterate_pagerank(corpus, DAMPING)
    print(f"PageRank Results from Iteration")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")

def crawl(directory):
    """
    Parse a directory of HTML pages and check for links to other pages.
    Return a dictionary where each key is a page, and values are
    a list of all other pages in the corpus that are linked to by the page.
    """
    pages = dict()

    # Extract all links from HTML files
    for filename in os.listdir(directory):
        if not filename.endswith(".html"):
            continue
        with open(os.path.join(directory, filename)) as f:
            contents = f.read()
            links = re.findall(r"<a\s+(?:[^>]*?)href=\"([^\"]*)\"", contents)
            pages[filename] = set(links) - {filename}

    # Only include links to other pages in the corpus
    for filename in pages:
        pages[filename] = set(
            link for link in pages[filename]
            if link in pages
        )

    return pages

def transition_model(corpus, page, damping_factor):
    """
    Return a probability distribution over which page to visit next,
    given a current page.

    With probability `damping_factor`, choose a link at random
    linked to by `page`. With probability `1 - damping_factor`, choose
    a link at random chosen from all pages in the corpus.
    """
    distribution = {}
    n = len(corpus)

    # page has outgoing links on it
    if corpus[page]:
        
        # Base prob, random jump to any page
        for p in corpus:
            distribution[p] = (1 - damping_factor) / n
        
        # Add damping factor prob to linked pages
        num_links = len(corpus[page])
        for linked_page in corpus[page]:
            distribution[linked_page] += damping_factor / num_links
    
    # Page has no outgoing links
    else:  
        
        # Distribute across all pages
        for p in corpus:
            distribution[p] = 1 / n
    
    return distribution

def sample_pagerank(corpus, damping_factor, n):
    """
    Return PageRank values for each page by sampling `n` pages
    according to transition model, starting with a page at random.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """
    visit = {}
    
    # Initialize all pages with count 0
    for p in corpus:
        visit[p] = 0
    
    current = random.choice(list(corpus.keys()))

    # Repeat n times incrementing the count by 1
    for i in range(n):
        visit[current] += 1

        # Using transition model, get the probabilities variable
        probabilities = transition_model(corpus, current, damping_factor)

        # Choose the next page randomly based on that probability distribution
        current = random.choices(
            population=list(probabilities.keys()),
            weights=list(probabilities.values()),
            k = 1
        )[0]

    for p in visit:
        visit[p] /= n

    return visit   

def iterate_pagerank(corpus, damping_factor):
    """
    Return PageRank values for each page by iteratively updating
    PageRank values until convergence.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """
    N = len(corpus)
    # pagerank = 1/N for all pages in corpus
    pagerank = {page: 1 / N for page in corpus}

    # Pages with no outgoing links should be treated as linking to every page in the corpus.
    adj_corpus = {}
    for page, link in corpus.items():
        # if no links 
        if len(link) == 0:
            adj_corpus[page] = set(corpus.keys()) # then the adj_corpus is equal to set corpus.keys to keep probability mass
        else:
            adj_corpus[page] = link
    
    # flag to check if converged
    converged = False

    # Repeat until PageRank values stabilize
    while not converged: 
        new_ranks = {} # Store updated PageRank values
        converged = True # Assume convergence

        # Compute the base PageRank term (random jump): (1 - d) / N
        for page in pagerank:
            
            # (Random Surfer Probability) PR(p) = (1 - damping_factor) / N terms in the formula
            rank = (1 - damping_factor) / N
            
            # Stores contributions from pages linking to "page"
            total = 0
            
            # Iterate over all pages to compute contributions from pages that link to "page"
            for possible_page in adj_corpus:
            
                # Check if possible page links to the current one
                if page in adj_corpus[possible_page]:
                        
                    # Add the contribution from possible page to total, using the fórmula: 
                    # PR(q)/L(q) where L(q) is number of links on q
                    total += pagerank[possible_page] / len(adj_corpus[possible_page])

            # Add the contributions from all linking pages multiplied by damping factor
            # PR(p) = (1-d)/N + d * sum(PR(q)/L(q))
            rank += damping_factor * total
            new_ranks[page] = rank   

            # Check for convergence, if PR changed more than tolerance (0.001), keep iterating
            if abs(new_ranks[page] - pagerank[page]) > 0.001:
                converged = False
        
        # set pagerank to new values for the next iteration
        pagerank = new_ranks
    return pagerank

if __name__ == "__main__":
    main()
