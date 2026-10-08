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

def process_credits_for_year(year):
    """Lê o CSV do ano, busca diretores e atores na API, e sobrescreve o arquivo."""
    filename = f"tmdb_movies_{year}.csv"
    
    if not os.path.exists(filename):
        # Arquivo não existe para esse ano, ignora
        return 0
        
    df = pd.read_csv(filename)
    
    # O PULO DO GATO: Se o arquivo já contém as colunas, pula para o próximo ano.
    # Assim, se a internet cair, você não perde o que já fez!
    if 'director' in df.columns and 'cast' in df.columns:
        print(f"Arquivo {filename} já contém as colunas 'director' e 'cast'. Pulando ano {year}...")
        return 0
        
    print(f"\n--- Iniciando enriquecimento (elenco e diretor) do ano {year} ---")
    
    directors = []
    casts = []
    
    total_movies = len(df)
    
    for index, row in df.iterrows():
        movie_id = row['id']
        credits_url = f"https://api.themoviedb.org/3/movie/{movie_id}/credits"
        
        director_name = ""
        cast_names = ""
        
        retries = 3
        while retries > 0:
            try:
                resp = requests.get(credits_url, headers=HEADERS, timeout=10)
                
                if resp.status_code == 200:
                    data = resp.json()
                    
                    # Extrair Diretor (pegamos todos com job='Director')
                    crew = data.get('crew', [])
                    movie_directors = [member['name'] for member in crew if member.get('job') == 'Director']
                    director_name = ", ".join(movie_directors)
                    
                    # Extrair Elenco (vamos pegar os top 5 atores principais)
                    cast = data.get('cast', [])
                    top_cast = [member['name'] for member in cast[:5]]
                    cast_names = ", ".join(top_cast)
                    
                    break
                elif resp.status_code == 429:
                    retry_after = int(resp.headers.get("Retry-After", 1))
                    time.sleep(retry_after)
                    retries -= 1
                elif resp.status_code == 404:
                    # Filme não encontrado na API
                    break
                else:
                    break
            except requests.exceptions.RequestException:
                # Cai aqui se a conexão TCP for resetada ou der Timeout
                time.sleep(2)
                retries -= 1
        
        directors.append(director_name)
        casts.append(cast_names)
        
        # Rate limit da API (permite aprox. 40 requisições por segundo)
        time.sleep(0.025)
        
        if (index + 1) % 100 == 0:
            print(f"[{year}] Progresso: {index + 1}/{total_movies} filmes processados.")
            
    # Adiciona as novas colunas ao DataFrame
    df['director'] = directors
    df['cast'] = casts
    
    # Salva no mesmo arquivo para manter tudo organizado
    df.to_csv(filename, index=False)
    print(f"-> Ano {year} enriquecido com sucesso! Salvo em '{filename}'.")
    
    return total_movies

def main():
    print("Iniciando script de enriquecimento de diretores e elenco...")
    
    total_enriched = 0
    
    # Vai de 2026 até 1900 de trás pra frente
    for year in range(2026, 1899, -1):
        qtd = process_credits_for_year(year)
        total_enriched += qtd
        
    print(f"\nEnriquecimento total finalizado! Filmes atualizados nesta sessão: {total_enriched}")

if __name__ == "__main__":
    main()
