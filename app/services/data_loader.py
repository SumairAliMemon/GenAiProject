"""Data loading service for various file formats."""
import csv
import os
from pathlib import Path
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)


class DataLoader:
    """Load data from CSV, TXT, and PDF files."""
    
    def __init__(self, data_dir: str = "app"):
        """Initialize the data loader.
        
        Args:
            data_dir: Directory containing data files
        """
        self.data_dir = Path(data_dir)
        
    def load_csv(self, filename: str) -> List[Dict[str, Any]]:
        """Load data from CSV file.
        
        Args:
            filename: Name of the CSV file
            
        Returns:
            List of dictionaries containing the data
        """
        file_path = self.data_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"CSV file not found: {file_path}")
            
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                data.append(row)
                
        logger.info(f"Loaded {len(data)} records from {filename}")
        return data
    
    def load_txt(self, filename: str) -> str:
        """Load data from TXT file.
        
        Args:
            filename: Name of the TXT file
            
        Returns:
            Text content as string
        """
        file_path = self.data_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"TXT file not found: {file_path}")
            
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        logger.info(f"Loaded text from {filename}, length: {len(content)} chars")
        return content
    
    def load_pdf(self, filename: str) -> str:
        """Load data from PDF file (requires PyPDF2).
        
        Args:
            filename: Name of the PDF file
            
        Returns:
            Extracted text content
        """
        file_path = self.data_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")
            
        try:
            from PyPDF2 import PdfReader
            
            reader = PdfReader(file_path)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
                
            logger.info(f"Loaded PDF from {filename}, length: {len(text)} chars")
            return text
        except ImportError:
            logger.error("PyPDF2 not installed. Install with: pip install PyPDF2")
            raise
    
    def list_files(self, extension: str = None) -> List[str]:
        """List all files in the data directory.
        
        Args:
            extension: Filter by file extension (e.g., '.csv', '.txt')
            
        Returns:
            List of filenames
        """
        if extension:
            files = list(self.data_dir.glob(f"*{extension}"))
        else:
            files = list(self.data_dir.glob("*"))
            
        return [f.name for f in files if f.is_file()]


__all__ = ["DataLoader"]
