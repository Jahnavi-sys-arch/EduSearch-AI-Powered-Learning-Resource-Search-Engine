import ssl
from transformers import pipeline

# Disable SSL certificate verification (for temporary testing)
ssl._create_default_https_context = ssl._create_unverified_context

# Load the summarization model
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

def summarize_text(text):
    # Check if text is empty or None
    if not text:
        return ""

    # Generate the summary using the model
    summary = summarizer(text, max_length=130, min_length=30, do_sample=False)
    
    # Return the summary text
    return summary[0]['summary_text']

# Test the function
if __name__ == "__main__":
    text = """Your input text goes here. This can be a long article or a paragraph 
    that you want to summarize using the model. The summarizer will condense it 
    into a more concise form."""
    
    summary = summarize_text(text)
    print("Summary:", summary)
