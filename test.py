from mimetypes import knownfiles
from typing import List, Tuple
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import DashScopeEmbeddings
import os


DASHSCOPE_API_KEY = os.getenv('DASHSCOPE_API_KEY')

# def extract_text_with_page_numbers(pdf: PdfReader) -> Tuple[str, List[Tuple[str, int]]]:
#     """
#     从PDF中提取文本并记录每个字符对应的页码
    
#     参数:
#         pdf: PDF文件对象
    
#     返回:
#         text: 提取的文本内容
#         char_page_mapping: 每个字符对应的页码列表
#     """
#     text = ""
#     char_page_mapping = []

#     for page_number, page in enumerate(pdf.pages, start=1):
#         extracted_text = page.extract_text()
#         if extracted_text:
#             text += extracted_text
#             # 为当前页面的每个字符记录页码
#             char_page_mapping.extend([page_number] * len(extracted_text))
#         else:
#             print(f"No text found on page {page_number}.")

#     return text, char_page_mapping

# pdf = PdfReader(r"JCT_SBC_2016_Q_unlocked.pdf")
# text, char_page_mapping = extract_text_with_page_numbers(pdf)
# # print(text) 

# text_splitter = RecursiveCharacterTextSplitter(
#         separators=["\n\n", "\n", ".", " ", ""],
#         chunk_size=800,
#         chunk_overlap=200,
#         length_function=len,
#     )

#     # 分割文本
# chunks = text_splitter.split_text(text)
# print(f"文本被分割成 {len(chunks)} 个块。")

embeddings = DashScopeEmbeddings(
        model="text-embedding-v1",
        dashscope_api_key=DASHSCOPE_API_KEY,
    )
    
#     # 从文本块创建知识库
# knowledgeBase = FAISS.from_texts(chunks, embeddings)
# knowledgeBase.save_local(r"./test")

# print(type(chunks))  # 打印分割后的文本类型
# print(type(knowledgeBase))嗯
knowledgeBase = FAISS.load_local(r"./test", embeddings, allow_dangerous_deserialization=True)

query = 'if a contractor is found to be in violation of the quality assurance, what are the consequences? what actions should be taken?'
#query = "客户经理每年评聘申报时间是怎样的？"
docs = knowledgeBase.similarity_search(query,k=10)
print(type(docs))


context = "\n\n".join([doc.page_content for doc in docs])
print(context)
