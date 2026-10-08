import os
import time
import requests
import pandas as pd
from dotenv import load_dotenv

# Carrega as chaves do arquivo .env
load_dotenv()
API_TOKEN = os.getenv('API_TOKEN')

HEADERS = {
    "accept": "application/json",
    "Authorization": f"Bearer {API_TOKEN}"
}

def process_year(year, min_rating=None, max_pages=50):
    """Busca e enriquece todos os filmes de um ano específico e salva num CSV isolado."""
    base_url = "https://api.themoviedb.org/3/discover/movie"
    movies_of_year = []
    
    page = 1
    total_pages = 1
    
    print(f"\n--- Iniciando extração do ano {year} ---")
    
    while page <= total_pages:
        params = {
            "include_adult": "false",
            "include_video": "false",
            "language": "en-US", 
            "primary_release_year": year,
            "page": page,
            "sort_by": "popularity.desc"
        }
        
        if min_rating is not None:
            params["vote_average.gte"] = min_rating
            params["vote_count.gte"] = 10 
            
        try:
            response = requests.get(base_url, headers=HEADERS, params=params, timeout=10)
        except requests.exceptions.RequestException as e:
            print(f"Erro de conexão na API principal: {e}. Tentando página {page} de novo em 5s...")
            time.sleep(5)
            continue
            
        if response.status_code == 200:
            data = response.json()
            results = data.get('results', [])
            total_pages = min(data.get('total_pages', 1), max_pages)
            
            # Para cada filme desta página, busca os detalhes adicionais
            for movie in results:
                movie_id = movie['id']
                details_url = f"https://api.themoviedb.org/3/movie/{movie_id}"
                
                retries = 3
                while retries > 0:
                    try:
                        det_resp = requests.get(details_url, headers=HEADERS, timeout=10)
                        
                        if det_resp.status_code == 200:
                            details = det_resp.json()
                            movie['budget'] = details.get('budget', 0)
                            movie['revenue'] = details.get('revenue', 0)
                            movie['runtime'] = details.get('runtime', 0)
                            movie['imdb_id'] = details.get('imdb_id', '')
                            
                            companies = details.get('production_companies', [])
                            movie['production_companies'] = ", ".join([c['name'] for c in companies])
                            break
                        elif det_resp.status_code == 429:
                            retry_after = int(det_resp.headers.get("Retry-After", 1))
                            time.sleep(retry_after)
                            retries -= 1
                        else:
                            break # Pula os detalhes extras desse filme se der erro grave HTTP
                    except requests.exceptions.RequestException:
                        # Cai aqui se a conexão TCP for resetada (ConnectionResetError) ou Timeout
                        time.sleep(2)
                        retries -= 1
                
                movies_of_year.append(movie)
                
                # Rate limit da API (permite aprox. 40 requisições por segundo)
                time.sleep(0.025) 
                
            print(f"[{year}] Página {page}/{total_pages} processada. Filmes extraídos: {len(movies_of_year)}")
            page += 1
            
        elif response.status_code == 429:
            # Rate limit na busca por página
            retry_after = int(response.headers.get("Retry-After", 1))
            time.sleep(retry_after)
        else:
            print(f"Erro {response.status_code} na busca do ano {year}. Pulando página.")
            break
            
    # Ao final do ano, salva todos os dados encontrados em um CSV isolado
    if movies_of_year:
        df = pd.DataFrame(movies_of_year)
        
        cols_to_keep = [
            'id', 'imdb_id', 'title', 'original_title', 'release_date', 'popularity', 
            'vote_average', 'vote_count', 'genre_ids', 'original_language',
            'budget', 'revenue', 'runtime', 'production_companies'
        ]
        
        cols_to_keep = [col for col in cols_to_keep if col in df.columns]
        df = df[cols_to_keep]
        
        filename = f"tmdb_movies_{year}.csv"
        df.to_csv(filename, index=False)
        print(f"-> Ano {year} concluído! Salvo em '{filename}' com {len(df)} filmes.")
        return len(df)
    
    return 0

def main():
    print("Iniciando extração robusta de dados do TMDB...")
    
    MIN_RATING = None # Pode colocar 6.5, etc., se quiser filtrar
    MAX_PAGES = 50    # 50 páginas x 20 filmes = 1000 filmes por ano
    total_extracted = 0
    
    for year in range(2026, 1899, -1):
        
        filename = f"tmdb_movies_{year}.csv"
        
        # O PULO DO GATO: Se o arquivo já existe, pula para o próximo ano.
        # Isso significa que se a sua internet cair, o script continua de onde parou!
        if os.path.exists(filename):
            print(f"Arquivo {filename} já existe. Pulando ano {year}...")
            continue
            
        qtd = process_year(year, min_rating=MIN_RATING, max_pages=MAX_PAGES)
        total_extracted += qtd
        
    print(f"\nExtração total finalizada! Novos filmes baixados nesta sessão: {total_extracted}")
    print("DICA: Você pode juntar todos os arquivos CSV em um só depois usando o pandas!")

if __name__ == "__main__":
    main()
